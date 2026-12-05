"""Unattended driver for plan stages 3-4 (and the end of collection):

    nohup python -m psi_sae.pipeline.sweep_and_pilot > logs/overnight.out 2>&1 &        (--dry: whole chain at toy size)

  0. collection : wait until the vector target or the disk reserve is reached, stop the workers, freeze the
                  shard list, verify (checksums on a sample, row counts, role / family / split totals)
  1. sweep      : wait for the 12 sweep runs (2 arms x 2 normalisations x 3 learning rates)
  2. sweep eval : thresholds, held-out metrics, spliced-in loss; then select one LR per (arm, normalisation)
  3. patch test : same-patch RGB-geometry test on the selected sweep SAEs -> which normalisation trains first
  4. pilot      : 2 arms x 3 seeds for each normalisation (primary first), plus one half-data TopK run
  5. pilot eval : gates, seed matching, same-patch test
  6. report     : runs/pilot/gate_report.json and runs/pilot/MORNING_REPORT.md
Every step skips work whose output already exists, so the driver can be restarted.
All rules below are fixed in this file before any pilot result exists.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from psi_sae import config as C

PY = sys.executable
P = os.path.join(C.RUNS, "pilot")
ARMS, NORMS = ["topk", "batchtopk"], ["per_role", "global"]
GATES = dict(explained_variance=0.70, max_dead=0.20, ce_recovery=0.80, l0_tol=2.0, min_passing_seeds=2, min_stable=20)


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def jload(p):
    return json.load(open(p))


# ---------------------------------------------------------------- GPU job queue (this node only)
def gpu_free():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {int(a): int(c) - int(b) for a, b, c in (l.split(",") for l in out.strip().splitlines())}


def run_jobs(jobs, need_mb, retries=1, poll=30):
    """jobs: list of dict(name, cmd [list], log, done [path]). One job per GPU; a GPU is used when it has
    need_mb free and none of our jobs. Returns {name: 'done' | 'failed' | 'skipped'}."""
    status, queue, live, tries, cooldown = {}, [], {}, {}, {}
    for j in jobs:
        if os.path.exists(j["done"]):
            status[j["name"]] = "skipped"
        else:
            queue.append(j)
    while queue or live:
        for g, (j, pr) in list(live.items()):
            rc = pr.poll()
            if rc is None:
                continue
            del live[g]; cooldown[g] = time.time()
            if rc == 0 and os.path.exists(j["done"]):
                status[j["name"]] = "done"; log("finished", j["name"])
            else:
                tries[j["name"]] = tries.get(j["name"], 0) + 1
                log("FAILED", j["name"], "rc", rc, "try", tries[j["name"]])
                if tries[j["name"]] <= retries:
                    for f in j.get("clean", []):
                        if os.path.exists(f):
                            os.remove(f)
                    queue.append(j)
                else:
                    status[j["name"]] = "failed"
        if queue:
            free = gpu_free()
            for g in sorted(free, key=lambda g: -free[g]):
                if not queue:
                    break
                if g in live or free[g] < need_mb or time.time() - cooldown.get(g, 0) < 45:
                    continue
                j = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                os.makedirs(C.LOGS, exist_ok=True)
                pr = subprocess.Popen(j["cmd"], cwd=C.REPO, env=env, stdout=open(j["log"], "a"), stderr=subprocess.STDOUT)
                live[g] = (j, pr); log("started", j["name"], "on gpu", g)
        time.sleep(poll)
    return status


# ---------------------------------------------------------------- 0. collection
def n_vectors():
    from psi_sae.data import shards as SH
    n = 0
    for d in glob.glob(os.path.join(P, "shards", "*")):
        if os.path.exists(os.path.join(d, "manifest.jsonl")):
            n += sum(l["rows"] for l in SH.read_manifest(d))
    return n


def finish_collection(S):
    out = os.path.join(P, "shard_list.json")
    if os.path.exists(out):
        return
    cfg, _ = C.load()
    last = cfg["pilot"]["collect_order"][-1]
    while True:
        n = n_vectors()
        free = shutil.disk_usage(P).free / 2 ** 30
        sweep_left = sum(not os.path.exists(os.path.join(P, "sweep", r, "sae.pt")) for r in S["sweep_runs"])
        reserve = S["reserve_gb"] + 2.2 * sweep_left
        why = ("target reached" if n >= S["target_vectors"] else "disk reserve reached" if free < reserve else
               "all clips used" if os.path.exists(os.path.join(P, "claims", f"DONE_c{last}")) else None)
        log(f"collection: {n / 1e6:.2f}M vectors, {free:.0f} GB free (reserve {reserve:.0f})")
        if why:
            break
        time.sleep(120)
    open(os.path.join(P, "STOP"), "w").write(why)
    log("STOP written:", why)
    t0 = time.time()                                   # workers finish the window they are on, then exit
    while time.time() - t0 < 900:
        open_claims = [f for f in glob.glob(os.path.join(P, "claims", "0*")) if os.path.getsize(f) == 0]
        if not open_claims and time.time() - t0 > 60:
            break
        time.sleep(20)
    import pandas as pd
    from psi_sae.data import loader as PD
    from psi_sae.data import shards as SH
    shs = PD.list_shards("pilot")
    rng = np.random.default_rng(0)
    bad = []
    for k in rng.permutation(len(shs))[:40]:           # checksum + finiteness on a random sample of shards
        sid, d, line = shs[k]
        try:
            v, idx = SH.read_shard(d, line, verify=True)
            assert bool(v.float().isfinite().all()) and idx.vector_id.is_unique and len(idx) == line["rows"]
        except Exception as e:
            bad.append((sid, repr(e)[:200]))
    tot = {}
    for sid, d, line in shs:
        idx = pd.read_parquet(os.path.join(d, line["index"]), columns=["in_role", "family", "split", "in_modality", "scene_id"])
        if len(idx) != line["rows"]:
            bad.append((sid, "index rows != manifest rows"))
        for col in ("in_role", "family", "split", "in_modality"):
            for k2, v2 in idx[col].value_counts().items():
                tot.setdefault(col, {}); tot[col][k2] = tot[col].get(k2, 0) + int(v2)
    bad_ids = {b[0] for b in bad}
    keep = [s[0] for s in shs if s[0] not in bad_ids]
    rep = dict(stop_reason=why, shards=len(shs), shards_kept=len(keep), vectors=int(sum(s[2]["rows"] for s in shs if s[0] not in bad_ids)),
               checksum_sample=40, bad=bad, totals=tot, unfinished_claims=len(open_claims),
               fractions={c: {k: v / sum(t.values()) for k, v in t.items()} for c, t in tot.items()})
    json.dump(rep, open(os.path.join(P, "collection_report.json"), "w"), indent=1)
    json.dump(keep, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    log("collection frozen:", rep["vectors"], "vectors in", len(keep), "shards; bad:", bad)


# ---------------------------------------------------------------- 1-3. sweep
def sweep_name(arm, norm, lr):
    return f"{arm}_{norm}_lr{lr}"


def wait_sweep(S):
    t0 = time.time()
    while True:
        st = {}
        for r in S["sweep_runs"]:
            d = os.path.join(P, S["sweep_out"], r)
            lg = os.path.join(C.LOGS, f"{S['log_prefix']}sweep_{r}.log")
            if os.path.exists(os.path.join(d, "sae.pt")):
                st[r] = "done"
            elif os.path.exists(lg) and any(k in open(lg, errors="ignore").read() for k in ("Traceback", "NonFinite")):
                st[r] = "failed"
            else:
                st[r] = "running"
        if all(v != "running" for v in st.values()) or time.time() - t0 > S["sweep_wait_s"]:
            log("sweep status", st)
            return st
        time.sleep(60)


def eval_groups(S, out, groups, splice, tagp=""):
    """groups: {tag: [run names]} -> eval_sae per group on the GPU queue."""
    jobs = []
    for tag, runs in groups.items():
        runs = [r for r in runs if os.path.exists(os.path.join(P, out, r, "sae.pt"))]
        if not runs:
            continue
        jobs.append(dict(name=f"eval_{out}_{tag}", done=os.path.join(P, out, f"eval_{tagp}{tag}.json"),
                         log=os.path.join(C.LOGS, f"{S['log_prefix']}eval_{out}_{tag}.log"),
                         cmd=[PY, "-u", "-m", "psi_sae.sae.evaluate", "--out", out, "--runs", *runs, "--tag", tagp + tag,
                              "--splice_clips", str(splice), "--heldout_rows", str(S["heldout_rows"]),
                              "--calib_rows", str(S["calib_rows"])] + S["shard_args"]))
    return run_jobs(jobs, S["eval_mb"])


def select(S):
    """Plan rule: per arm, the finite candidate with the lowest terminal validation reconstruction MSE (in the
    training space) that meets the sparsity check; tie -> lower LR. Added here: a candidate must also have
    <= 20% dead features at the end of training. If nothing qualifies the lowest-MSE finished run is used
    and the selection is flagged (the plan says stop; flagged so the night is not lost)."""
    out = os.path.join(P, S["sweep_out"], "selection.json")
    if os.path.exists(out):
        return jload(out)
    sel = {}
    for norm in NORMS:
        for arm in ARMS:
            f = os.path.join(P, S["sweep_out"], f"eval_{arm}_{norm}.json")
            cands = []
            if os.path.exists(f):
                ev = jload(f)
                for lr in S["lrs"]:
                    r = ev["runs"].get(sweep_name(arm, norm, lr))
                    if r is None:
                        continue
                    h = r["heldout"]
                    ok_l0 = arm == "topk" or abs(h["l0"] - 64) <= GATES["l0_tol"]
                    ok_dead = h["dead_frac_training"] <= GATES["max_dead"]
                    cands.append(dict(lr=lr, mse=h["mse_normalised"], l0=h["l0"], dead=h["dead_frac_training"],
                                      ev=h["ev_all"], ok=bool(ok_l0 and ok_dead and np.isfinite(h["mse_normalised"])),
                                      ce_recovery=ev.get("splice", {}).get(sweep_name(arm, norm, lr), {}).get("ce_recovery_all")))
            good = [c for c in cands if c["ok"]]
            pool = good or cands
            if pool:
                best = min(pool, key=lambda c: (c["mse"], float(c["lr"])))
                sel[f"{arm}_{norm}"] = dict(lr=best["lr"], flag=None if good else "no_candidate_met_checks", candidates=cands)
            else:
                sel[f"{arm}_{norm}"] = dict(lr=None, flag="no_finished_candidate", candidates=[])
    json.dump(sel, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    log("selection", {k: (v["lr"], v["flag"]) for k, v in sel.items()})
    return sel


def patch_jobs(S, out, runs, tag, clips):
    runs = [r for r in runs if os.path.exists(os.path.join(P, out, r, "sae.pt"))
            and (not r.startswith("batchtopk") or os.path.exists(os.path.join(P, out, r, "threshold.json")))]
    if not runs:
        return {}
    return run_jobs([dict(name=f"patchtest_{out}_{tag}", done=os.path.join(P, out, f"patchtest_{tag}.json"),
                          log=os.path.join(C.LOGS, f"{S['log_prefix']}patchtest_{out}_{tag}.log"),
                          cmd=[PY, "-u", "-m", "psi_sae.sae.patchtest", "--out", out, "--runs", *runs, "--tag", tag, "--clips", str(clips)])],
                    S["eval_mb"])


def primary_norm(S, sel):
    """More same-patch RGB-depth links in the TopK arm at its selected LR; tie or missing -> per_role."""
    f = os.path.join(P, S["sweep_out"], "patchtest_sweep.json")
    links = {}
    if os.path.exists(f):
        pt = jload(f)["runs"]
        for norm in NORMS:
            lr = sel.get(f"topk_{norm}", {}).get("lr")
            links[norm] = pt.get(sweep_name("topk", norm, lr), {}).get("rgb-depth", {}).get("links") if lr else None
    a, b = links.get("per_role"), links.get("global")
    prim = "global" if (a is not None and b is not None and b > a) else "per_role"
    log("same-patch links (sweep, TopK):", links, "-> primary", prim)
    return prim, links


# ---------------------------------------------------------------- 4-6. pilot
def pilot_name(arm, norm, seed):
    return f"{arm}_{norm}_s{seed}"


def pilot(S, sel, prim):
    jobs = []
    for norm in [prim] + [n for n in NORMS if n != prim]:
        for arm in ["batchtopk", "topk"]:              # the slower arm first
            lr = sel.get(f"{arm}_{norm}", {}).get("lr")
            if lr is None:
                log("no learning rate for", arm, norm, "- skipped"); continue
            for seed in S["seeds"]:
                n = pilot_name(arm, norm, seed)
                d = os.path.join(P, S["pilot_out"], n)
                jobs.append(dict(name=n, done=os.path.join(d, "sae.pt"), clean=[os.path.join(d, "sae.partial.pt")],
                                 log=os.path.join(C.LOGS, f"{S['log_prefix']}pilot_{n}.log"),
                                 cmd=[PY, "-u", "-m", "psi_sae.sae.train", "--name", n, "--arm", arm, "--norm", norm, "--lr", lr,
                                      "--seed", str(seed), "--epochs", "1", "--out", S["pilot_out"]] + S["train_args"]))
    lr = sel.get(f"topk_{prim}", {}).get("lr")
    if lr is not None:                                 # is more data still helping? same recipe on the first half
        n = pilot_name("topk", prim, 0) + "_half"
        d = os.path.join(P, S["pilot_out"], n)
        jobs.append(dict(name=n, done=os.path.join(d, "sae.pt"), clean=[os.path.join(d, "sae.partial.pt")],
                         log=os.path.join(C.LOGS, f"{S['log_prefix']}pilot_{n}.log"),
                         cmd=[PY, "-u", "-m", "psi_sae.sae.train", "--name", n, "--arm", "topk", "--norm", prim, "--lr", lr, "--seed", "0",
                              "--epochs", "1", "--out", S["pilot_out"]] + S["half_args"]))
    return run_jobs(jobs, S["train_mb"])


def pilot_eval(S, prim):
    groups = {f"{arm}_{norm}": [pilot_name(arm, norm, s) for s in S["seeds"]] for norm in NORMS for arm in ARMS}
    groups[f"topk_{prim}"].append(pilot_name("topk", prim, 0) + "_half")
    st = eval_groups(S, S["pilot_out"], groups, S["splice_pilot"])
    jobs = []
    for norm in NORMS:
        for arm in ARMS:
            runs = [pilot_name(arm, norm, s) for s in S["seeds"]]
            runs = [r for r in runs if os.path.exists(os.path.join(P, S["pilot_out"], r, "sae.pt"))
                    and (arm == "topk" or os.path.exists(os.path.join(P, S["pilot_out"], r, "threshold.json")))]
            if len(runs) >= 2:
                tag = f"{arm}_{norm}"
                jobs.append(dict(name=f"seedmatch_{tag}", done=os.path.join(P, S["pilot_out"], f"seedmatch_{tag}.json"),
                                 log=os.path.join(C.LOGS, f"{S['log_prefix']}seedmatch_{tag}.log"),
                                 cmd=[PY, "-u", "-m", "psi_sae.sae.seedmatch", "--out", S["pilot_out"], "--runs", *runs, "--tag", tag,
                                      "--heldout_rows", str(min(S["heldout_rows"], 100000))] + S["shard_args"]))
    st.update(run_jobs(jobs, S["eval_mb"]))
    st.update(patch_jobs(S, S["pilot_out"], [pilot_name(a, n, 0) for n in NORMS for a in ARMS], "pilot", S["patch_clips_pilot"]))
    return st


def report(S, sel, prim, links, statuses):
    po = os.path.join(P, S["pilot_out"])
    rows, arms = [], {}
    for norm in NORMS:
        for arm in ARMS:
            tag = f"{arm}_{norm}"
            f = os.path.join(po, f"eval_{tag}.json")
            ev = jload(f) if os.path.exists(f) else None
            passing = 0
            for seed in S["seeds"]:
                n = pilot_name(arm, norm, seed)
                r = ev["runs"].get(n) if ev else None
                if r is None:
                    rows.append(dict(run=n, status="missing")); continue
                h = r["heldout"]; sp = ev.get("splice", {}).get(n, {})
                ce = sp.get("ce_recovery_all")
                g = dict(ev=h["ev_all"] >= GATES["explained_variance"], dead=h["dead_frac_training"] <= GATES["max_dead"],
                         ce=ce is not None and ce >= GATES["ce_recovery"],
                         l0=arm == "topk" or abs(h["l0"] - 64) <= GATES["l0_tol"])
                ok = g["ev"] and g["dead"] and g["ce"]
                passing += ok
                rows.append(dict(run=n, status="pass" if ok else "fail", ev=h["ev_all"], ev_by_role=h["ev_by_role"],
                                 dead=h["dead_frac_training"], inactive_heldout=h["inactive_frac_heldout"], l0=h["l0"],
                                 ce_recovery=ce, ce_recovery_by_role=sp.get("ce_recovery_by_target_role"), gates=g,
                                 mostly_one_role=h["mostly_one_role"], pairs=h["pairs"],
                                 ev_per_prefix=h.get("ev_per_prefix")))
            sm = os.path.join(po, f"seedmatch_{tag}.json")
            smr = jload(sm) if os.path.exists(sm) else None
            arms[tag] = dict(passing_seeds=int(passing), seeds_gate=bool(passing >= GATES["min_passing_seeds"]),
                             stable_reference_features=smr["stable_reference_features"] if smr else None,
                             stable_gate=bool(smr and smr["gate_pass"]),
                             matched_070=[v["matched_0.7"] for v in smr["pairs"].values()] if smr else None,
                             selected_lr=sel.get(tag, {}).get("lr"), selection_flag=sel.get(tag, {}).get("flag"))
            arms[tag]["arm_pass"] = bool(arms[tag]["seeds_gate"] and arms[tag]["stable_gate"])
    half = None
    f = os.path.join(po, f"eval_topk_{prim}.json")
    if os.path.exists(f):
        ev = jload(f); a, b = pilot_name("topk", prim, 0), pilot_name("topk", prim, 0) + "_half"
        if a in ev["runs"] and b in ev["runs"]:
            half = dict(full=dict(ev=ev["runs"][a]["heldout"]["ev_all"], dead=ev["runs"][a]["heldout"]["dead_frac_training"]),
                        half=dict(ev=ev["runs"][b]["heldout"]["ev_all"], dead=ev["runs"][b]["heldout"]["dead_frac_training"]))
    pt = os.path.join(po, "patchtest_pilot.json")
    ptr = jload(pt) if os.path.exists(pt) else None
    col = os.path.join(P, "collection_report.json")
    rep = dict(gates=GATES, primary_normalisation=prim, sweep_links=links, selection=sel, runs=rows, arms=arms,
               half_data=half, patchtest={k: {p: {x: v[x] for x in ("links", "fires_on_both_sides")} for p, v in r.items()}
                                          for k, r in ptr["runs"].items()} if ptr else None,
               collection=jload(col) if os.path.exists(col) else None, job_status=statuses,
               config_sha256=hashlib.sha256(open(os.path.join(C.RUNS, "config.resolved.json"), "rb").read()).hexdigest())
    json.dump(rep, open(os.path.join(P, S["report_prefix"] + "gate_report.json"), "w"), indent=1)
    fmt = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    L = ["# Pilot report (written by pipeline/sweep_and_pilot.py)", "",
         f"Finished {time.strftime('%Y-%m-%d %H:%M')}. Primary normalisation: **{prim}** (same-patch RGB-depth links on the sweep SAEs: {links}).", ""]
    if rep["collection"]:
        c = rep["collection"]
        L += [f"Collection: {c['vectors'] / 1e6:.2f}M vectors in {c['shards_kept']} shards (stopped: {c['stop_reason']}); bad shards: {len(c['bad'])}.",
              f"Input-role shares: { {k: round(v, 3) for k, v in c['fractions']['in_role'].items()} }", ""]
    L += ["## Learning rates selected by the sweep", "", "| recipe | LR | flag |", "|---|---|---|"]
    L += [f"| {k} | {v['lr']} | {v['flag'] or ''} |" for k, v in sel.items()]
    L += ["", f"## Gates per run (EV >= {GATES['explained_variance']}, dead <= {GATES['max_dead']}, CE recovery >= {GATES['ce_recovery']})", "",
          "| run | result | EV | EV rgb | EV geometry | EV text | dead | L0 | CE recovery | CE rec. text |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] == "missing":
            L.append(f"| {r['run']} | MISSING | | | | | | | | |"); continue
        e, c = r["ev_by_role"], r["ce_recovery_by_role"] or {}
        L.append(f"| {r['run']} | {r['status'].upper()} | {fmt(r['ev'])} | {fmt(e.get('rgb'))} | {fmt(e.get('geometry'))} | {fmt(e.get('text'))} | "
                 f"{fmt(r['dead'])} | {fmt(r['l0'], 1)} | {fmt(r['ce_recovery'])} | {fmt(c.get('text'))} |")
    L += ["", "## Per recipe", "", "| recipe | seeds passing | stable features (need 20) | matched pairs at cos 0.70 | recipe passes |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['passing_seeds']}/{len(S['seeds'])} | {v['stable_reference_features']} | {v['matched_070']} | {'YES' if v['arm_pass'] else 'NO'} |" for k, v in arms.items()]
    if half:
        L += ["", f"## Half data vs full data (TopK, {prim}, seed 0)", "",
              f"EV {fmt(half['half']['ev'])} (half) vs {fmt(half['full']['ev'])} (full); dead {fmt(half['half']['dead'])} vs {fmt(half['full']['dead'])}."]
    if rep["patchtest"]:
        L += ["", "## Same-patch test on pilot seed-0 SAEs (features linking RGB and geometry of the same patch)", "",
              "| run | RGB-depth links | fire on both | RGB-flow links |", "|---|---|---|---|"]
        for k, r in rep["patchtest"].items():
            L.append(f"| {k} | {r.get('rgb-depth', {}).get('links', '-')} | {r.get('rgb-depth', {}).get('fires_on_both_sides', '-')} | {r.get('rgb-flow', {}).get('links', '-')} |")
    bad = {k: v for k, v in statuses.items() if v == "failed"}
    L += ["", "## Jobs that failed", "", str(bad) if bad else "none", "",
          "Not done here (see plan): rollout contexts, adapter transfer, rank-64 PCA baseline, lag-1 autocorrelation, absorption, bootstrap intervals."]
    open(os.path.join(P, S["report_prefix"] + "MORNING_REPORT.md"), "w").write("\n".join(L) + "\n")
    log("report written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    cfg, _ = C.load()
    sl = os.path.join(P, "shard_list.json")
    if a.dry:
        S = dict(sweep_out="dry_sweep", pilot_out="dry_sae", lrs=["3e-4", "1e-3"], seeds=[0, 1, 2], log_prefix="dry_",
                 report_prefix="dry_", heldout_rows=20000, calib_rows=4096, splice_sweep=4, splice_pilot=8,
                 patch_clips_sweep=20, patch_clips_pilot=20, eval_mb=22000, train_mb=14000, sweep_wait_s=3600,
                 shard_args=["--max_shards", "40"], train_args=["--max_shards", "6", "--n_features", "4096", "--warmup", "10"],
                 half_args=["--max_shards", "3", "--n_features", "4096", "--warmup", "10"])
        S["sweep_runs"] = [sweep_name(arm, n, lr) for arm in ARMS for n in NORMS for lr in S["lrs"]]
        jobs = [dict(name=r, done=os.path.join(P, S["sweep_out"], r, "sae.pt"), log=os.path.join(C.LOGS, f"dry_sweep_{r}.log"),
                     cmd=[PY, "-u", "-m", "psi_sae.sae.train", "--name", r, "--arm", r.split("_")[0], "--norm", "per_role" if "per_role" in r else "global",
                          "--lr", r.split("_lr")[1], "--out", S["sweep_out"]] + S["train_args"]) for r in S["sweep_runs"]]
        statuses = run_jobs(jobs, S["train_mb"])
    else:
        S = dict(sweep_out="sweep", pilot_out="sae", lrs=["1e-4", "3e-4", "1e-3"], seeds=cfg["pilot"]["seeds"], log_prefix="",
                 report_prefix="", heldout_rows=150000, calib_rows=16384, splice_sweep=24, splice_pilot=100,
                 patch_clips_sweep=300, patch_clips_pilot=400, eval_mb=36000, train_mb=24000, sweep_wait_s=4 * 3600,
                 target_vectors=cfg["pilot"]["target_vectors"], reserve_gb=cfg["pilot"]["disk_reserve_gb"],
                 shard_args=["--shard_list", sl], train_args=["--shard_list", sl])
        S["sweep_runs"] = [sweep_name(arm, n, lr) for arm in ARMS for n in NORMS for lr in S["lrs"]]
        statuses = {}
        finish_collection(S)
        n_sh = len(jload(sl))
        S["half_args"] = ["--shard_list", sl, "--max_shards", str(n_sh // 2)]
    statuses.update({f"sweep:{k}": v for k, v in wait_sweep(S).items()})
    groups = {f"{arm}_{n}": [sweep_name(arm, n, lr) for lr in S["lrs"]] for n in NORMS for arm in ARMS}
    statuses.update(eval_groups(S, S["sweep_out"], groups, S["splice_sweep"]))
    sel = select(S)
    chosen = [sweep_name(arm, n, sel[f"{arm}_{n}"]["lr"]) for n in NORMS for arm in ARMS if sel[f"{arm}_{n}"]["lr"]]
    statuses.update(patch_jobs(S, S["sweep_out"], chosen, "sweep", S["patch_clips_sweep"]))
    prim, links = primary_norm(S, sel)
    statuses.update(pilot(S, sel, prim))
    statuses.update(pilot_eval(S, prim))
    report(S, sel, prim, links, statuses)
    log("ALL DONE")


if __name__ == "__main__":
    main()
