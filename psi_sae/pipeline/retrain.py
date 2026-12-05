"""Retrain registered in config["retrain"]: both arms at LR 3e-4 (3 seeds) + a 5.5e-4 probe, then the same
checks as the pilot (gates, seed matching, same-patch test).

    nohup python -m psi_sae.pipeline.retrain > logs/retrain.out 2>&1 &
Outputs: runs/pilot/sae2/, runs/pilot/RETRAIN_REPORT.md, runs/pilot/retrain_gate_report.json
"""
import json
import os
import time

from psi_sae import config as C
from psi_sae.pipeline import sweep_and_pilot as RO

P, PY, GATES = RO.P, RO.PY, RO.GATES


def name(arm, norm, lr, seed):
    return f"{arm}_{norm}_lr{lr}_s{seed}"


def main():
    cfg, _ = C.load()
    rt = cfg["retrain"]
    out = rt["out"]
    sl = os.path.join(P, "shard_list.json")
    S = dict(log_prefix="rt_", heldout_rows=150000, calib_rows=16384, eval_mb=36000, train_mb=24000,
             shard_args=["--shard_list", sl])

    def job(arm, norm, lr, seed):
        n = name(arm, norm, lr, seed)
        d = os.path.join(P, out, n)
        return dict(name=n, done=os.path.join(d, "sae.pt"), clean=[os.path.join(d, "sae.partial.pt")],
                    log=os.path.join(C.LOGS, f"rt_{n}.log"),
                    cmd=[PY, "-u", "-m", "psi_sae.sae.train", "--name", n, "--arm", arm, "--norm", norm, "--lr", lr, "--seed", str(seed),
                         "--epochs", "1", "--out", out, "--shard_list", sl])
    main_jobs = {(a, n): [job(a, n, rt["lr"], s) for s in rt["seeds"]] for a, n in rt["recipes"]}
    probes = [job(a, n, rt["probe"]["lr"], rt["probe"]["seed"]) for a, n in rt["probe"]["recipes"]]
    # slower arm first; probes early so their answer arrives with the main runs
    order = main_jobs[("batchtopk", "per_role")] + [probes[0]] + main_jobs[("topk", "per_role")] + [probes[1]] + main_jobs[("topk", "global")]
    st = RO.run_jobs(order, S["train_mb"])
    groups = {f"{a}_{n}": [name(a, n, rt["lr"], s) for s in rt["seeds"]] for a, n in rt["recipes"]}
    for a, n in rt["probe"]["recipes"]:
        groups[f"{a}_{n}"].append(name(a, n, rt["probe"]["lr"], rt["probe"]["seed"]))
    st.update(RO.eval_groups(S, out, groups, 100))
    jobs = []
    for a, n in rt["recipes"]:
        runs = [name(a, n, rt["lr"], s) for s in rt["seeds"]]
        runs = [r for r in runs if os.path.exists(os.path.join(P, out, r, "sae.pt"))
                and (a == "topk" or os.path.exists(os.path.join(P, out, r, "threshold.json")))]
        if len(runs) >= 2:
            tag = f"{a}_{n}"
            jobs.append(dict(name=f"seedmatch_{tag}", done=os.path.join(P, out, f"seedmatch_{tag}.json"),
                             log=os.path.join(C.LOGS, f"rt_seedmatch_{tag}.log"),
                             cmd=[PY, "-u", "-m", "psi_sae.sae.seedmatch", "--out", out, "--runs", *runs, "--tag", tag,
                                  "--heldout_rows", "100000", "--shard_list", sl]))
    st.update(RO.run_jobs(jobs, S["eval_mb"]))
    st.update(RO.patch_jobs(S, out, [name(a, n, rt["lr"], 0) for a, n in rt["recipes"]] +
                            [name(a, n, rt["probe"]["lr"], rt["probe"]["seed"]) for a, n in rt["probe"]["recipes"]], "retrain", 400))
    # ---- report
    fmt = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    rows, arms = [], {}
    for tag, runs in groups.items():
        f = os.path.join(P, out, f"eval_{tag}.json")
        ev = json.load(open(f)) if os.path.exists(f) else None
        passing = 0
        for r in runs:
            x = ev["runs"].get(r) if ev else None
            if x is None:
                rows.append(dict(run=r, status="MISSING")); continue
            h = x["heldout"]; sp = ev.get("splice", {}).get(r, {}); ce = sp.get("ce_recovery_all")
            ok = h["ev_all"] >= GATES["explained_variance"] and h["dead_frac_training"] <= GATES["max_dead"] and ce is not None and ce >= GATES["ce_recovery"]
            probe = f"_lr{rt['probe']['lr']}_" in r
            passing += ok and not probe
            rows.append(dict(run=r, status="PASS" if ok else "FAIL", probe=probe, ev=h["ev_all"], ev_by_role=h["ev_by_role"],
                             dead=h["dead_frac_training"], l0=h["l0"], ce=ce, ce_by_role=sp.get("ce_recovery_by_target_role"),
                             mse_normalised=h["mse_normalised"], pairs=h["pairs"], mostly_one_role=h["mostly_one_role"]))
        sm = os.path.join(P, out, f"seedmatch_{tag}.json")
        smr = json.load(open(sm)) if os.path.exists(sm) else None
        arms[tag] = dict(passing_seeds=int(passing), stable=smr["stable_reference_features"] if smr else None,
                         matched_070=[v["matched_0.7"] for v in smr["pairs"].values()] if smr else None,
                         arm_pass=bool(passing >= GATES["min_passing_seeds"] and smr and smr["gate_pass"]))
    pt = os.path.join(P, out, "patchtest_retrain.json")
    ptr = json.load(open(pt))["runs"] if os.path.exists(pt) else {}
    json.dump(dict(gates=GATES, retrain=rt, runs=rows, arms=arms, job_status=st,
                   patchtest={k: {p: {x: v[x] for x in ("links", "fires_on_both_sides")} for p, v in r.items()} for k, r in ptr.items()}),
              open(os.path.join(P, "retrain_gate_report.json"), "w"), indent=1)
    L = ["# Retrain report (LR 3e-4, plus 5.5e-4 probe)", "", f"Finished {time.strftime('%Y-%m-%d %H:%M')}.", "",
         "| run | result | EV | EV rgb | EV geometry | EV text | dead | L0 | CE recovery | CE rec. text |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] == "MISSING":
            L.append(f"| {r['run']} | MISSING | | | | | | | | |"); continue
        e, c = r["ev_by_role"], r["ce_by_role"] or {}
        L.append(f"| {r['run']}{' (probe)' if r['probe'] else ''} | {r['status']} | {fmt(r['ev'])} | {fmt(e.get('rgb'))} | {fmt(e.get('geometry'))} | "
                 f"{fmt(e.get('text'))} | {fmt(r['dead'])} | {fmt(r['l0'], 1)} | {fmt(r['ce'])} | {fmt(c.get('text'))} |")
    L += ["", "| recipe | seeds passing | stable features | matched pairs at cos 0.70 | passes |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['passing_seeds']}/3 | {v['stable']} | {v['matched_070']} | {'YES' if v['arm_pass'] else 'NO'} |" for k, v in arms.items()]
    L += ["", "| run | RGB-depth links | fire on both | RGB-flow links |", "|---|---|---|---|"]
    L += [f"| {k} | {r.get('rgb-depth', {}).get('links', '-')} | {r.get('rgb-depth', {}).get('fires_on_both_sides', '-')} | {r.get('rgb-flow', {}).get('links', '-')} |" for k, r in ptr.items()]
    bad = {k: v for k, v in st.items() if v == "failed"}
    L += ["", "Failed jobs: " + (str(bad) if bad else "none")]
    open(os.path.join(P, "RETRAIN_REPORT.md"), "w").write("\n".join(L) + "\n")
    RO.log("retrain report written; ALL DONE")


if __name__ == "__main__":
    main()
