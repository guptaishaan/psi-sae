"""Agents for one feature: two proposers -> tester (two blinded rounds, code-scored) -> frozen description
-> blinded scorer on the audit-validation sets.

    python -m psi_sae.autointerp.label --tag <tag> --features 12 345 P1 [--parallel 6] [--stages propose test score]
    python -m psi_sae.autointerp.label --tag <tag> --features 12 --control wrong_label --from 345      (control runs, see autointerp/controls.py)

Outputs under runs/audit/<tag>/features/<id>/label/ : proposer_a.json, proposer_b.json, tester.json,
frozen.json (description + sha256, written once, never overwritten), score_<set>.json.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from psi_sae.autointerp import agents as AG
from psi_sae.autointerp import common as A
from psi_sae.autointerp import prompts as PR

KEYS = ["description", "fires_on", "does_not_fire_on", "modalities", "token_kinds", "localized", "geometry_claim",
        "ablation_prediction", "confidence"]
SCORE_SETS = ["score_det_a", "score_det_b", "score_loc"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def fdir(tag, fid, *p):
    return A.adir(tag, "features", str(fid), *p)


def load_manifest(tag, fid):
    return json.load(open(fdir(tag, fid, "manifest.json")))


def stage_files(tag, fid, set_name, exs, workdir, prefix, extra=None, order=None):
    """Copy the pictures of a set into the agent's folder under opaque names; return the public records."""
    order = list(range(len(exs))) if order is None else order
    pub, key = [], {}
    for n, i in enumerate(order):
        e = exs[i]
        qid = f"{prefix}_{n + 1:02d}"
        shutil.copyfile(fdir(tag, fid, set_name, e["file"]), os.path.join(workdir, qid + ".png"))
        rec = dict(id=qid, file=qid + ".png", metadata=e["meta"])
        if extra:
            rec.update(extra(e))
        pub.append(rec); key[qid] = i
    return pub, key


def valid_desc(j):
    return isinstance(j, dict) and all(k in j for k in KEYS) and isinstance(j["description"], str) and len(j["description"]) > 10


class UsageLimit(Exception):
    """The account's usage limit was reached. Nothing is written for the interrupted stage, so it is redone later."""


LIMIT = dict(hit=False, msg="")


def _limit_check(r):
    e = str(r.get("error") or "")
    if not r.get("ok") and "limit" in e.lower():
        LIMIT.update(hit=True, msg=e)
        raise UsageLimit(e)


def call(workdir, prompt, role, log_prefix, check, resume=None):
    """Run an agent; if the answer does not pass `check`, ask once more in the same session."""
    if LIMIT["hit"]:
        raise UsageLimit(LIMIT["msg"])
    r = AG.run(workdir, prompt, AG.MODELS[role], log_prefix, resume=resume)
    _limit_check(r)
    calls = [r]
    if r.get("ok") and not check(r.get("json")):
        r2 = AG.run(workdir, "Your last message did not contain the JSON object in the required format. "
                    "Reply again with only that JSON object in a ```json block.", AG.MODELS[role], log_prefix + "_fix",
                    resume=r["session_id"])
        _limit_check(r2)
        calls.append(r2)
        if r2.get("ok"):
            r = r2
    ok = bool(r.get("ok")) and check(r.get("json"))
    cost = sum(c.get("cost_usd") or 0 for c in calls)
    tok = {k: sum((c.get("tokens") or {}).get(k, 0) for c in calls) for k in ("input", "cache_write", "cache_read", "output")}
    return dict(ok=ok, json=r.get("json") if ok else None, text=r.get("text"), session_id=r.get("session_id"), cost_usd=cost,
                tokens=tok, seconds=sum(c.get("seconds") or 0 for c in calls), n_reads=sum(c.get("n_reads") or 0 for c in calls),
                violation=any(c.get("violation") for c in calls), outside_reads=sum((c.get("outside_reads") or [] for c in calls), []),
                model=AG.MODELS[role], models_used=r.get("models_used"), error=r.get("error"), workdir=workdir,
                transcripts=[c.get("transcript") for c in calls], prompt_sha256=AG.sha(prompt))


# ------------------------------------------------------------------ proposer

def propose(tag, fid, which):
    out = fdir(tag, fid, "label", f"proposer_{which}.json")
    if os.path.exists(out):
        return json.load(open(out))
    man = load_manifest(tag, fid)
    exs = man["sets"]["card"]
    wd = AG.new_workdir(tag, "w")
    rng = np.random.default_rng([ord(which), zlib.crc32(str(fid).encode())])
    grp = lambda e: dict(group=e["kind"] if e["act"] > 0 else "inactive", activation=e["rel"])
    pub, key = stage_files(tag, fid, "card", exs, wd, "ex", extra=grp, order=[int(i) for i in rng.permutation(len(exs))])
    json.dump(dict(n_examples=len(pub), examples=pub), open(os.path.join(wd, "card.json"), "w"), indent=1)
    r = call(wd, PR.PROPOSER, "proposer", fdir(tag, fid, "label", "logs", f"proposer_{which}"), valid_desc)
    r.update(which=which, key=key, prompt_hash=PR.PROMPT_HASH)
    json.dump(r, open(out, "w"), indent=1)
    return r


# ------------------------------------------------------------------ tester

def bal_acc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tpr = p[y].mean() if y.any() else np.nan
    tnr = (~p[~y]).mean() if (~y).any() else np.nan
    return float(np.nanmean([tpr, tnr]))


def feature_stats_text(tag, fid, man):
    """Code-computed facts about where the feature fires (break split), given to the tester."""
    exs = man["sets"]["card"]
    lines = []
    st = man["info"].get("stats_text")
    if st:
        return st
    return "(no statistics available)"


def round_result(exs, key, preds):
    rows, ya, pa, pb = [], [], [], []
    got = {p.get("id"): p for p in preds if isinstance(p, dict)}
    for qid, i in key.items():
        e = exs[i]; p = got.get(qid, {})
        fired = e["act"] > 0
        a, b = bool(p.get("A")), bool(p.get("B"))
        ya.append(fired); pa.append(a); pb.append(b)
        rows.append(f"{qid}: {'FIRES' if fired else 'does not fire'} (relative activation {e['rel']:.2f}); A said {'fires' if a else 'no'}"
                    f"{'' if a == fired else ' [WRONG]'}; B said {'fires' if b else 'no'}{'' if b == fired else ' [WRONG]'}")
    sa, sb = bal_acc(ya, pa), bal_acc(ya, pb)
    txt = "\n".join(rows) + f"\nBalanced accuracy this round: A {sa:.2f}, B {sb:.2f}"
    return txt, dict(A=sa, B=sb, n=len(ya), n_fired=int(sum(ya)), y=[bool(v) for v in ya], A_pred=pa, B_pred=pb)


def test(tag, fid):
    out = fdir(tag, fid, "label", "tester.json")
    if os.path.exists(out):
        return json.load(open(out))
    man = load_manifest(tag, fid)
    pa, pb = (json.load(open(fdir(tag, fid, "label", f"proposer_{w}.json"))) for w in "ab")
    res = dict(prompt_hash=PR.PROMPT_HASH, rounds=[], cost_usd=0.0, calls=[])
    if not (pa["ok"] and pb["ok"]):
        ok = [p for p in (pa, pb) if p["ok"]]
        res.update(ok=bool(ok), final=ok[0]["json"] if ok else None, note="only one proposer produced a description; tester skipped")
        json.dump(res, open(out, "w"), indent=1)
        return res
    wd = AG.new_workdir(tag, "w")
    lp = fdir(tag, fid, "label", "logs", "tester")
    ok_pred = lambda n: (lambda j: isinstance(j, dict) and isinstance(j.get("predictions"), list) and len(j["predictions"]) >= n)
    # round 1
    ex1 = man["sets"]["break_round1"]
    pub, key1 = stage_files(tag, fid, "break_round1", ex1, wd, "r1")
    json.dump(dict(examples=pub), open(os.path.join(wd, "round1.json"), "w"), indent=1)
    p1 = PR.TESTER_1.format(desc_a=PR.describe(pa["json"]), desc_b=PR.describe(pb["json"]), stats=man["info"].get("stats_text", "(none)"), n=len(pub))
    r1 = call(wd, p1, "tester", lp + "_1", ok_pred(len(pub)))
    res["calls"].append(r1)
    if not r1["ok"]:
        res.update(ok=False, error="round 1 failed"); json.dump(res, open(out, "w"), indent=1); return res
    txt1, s1 = round_result(ex1, key1, r1["json"]["predictions"])
    res["rounds"].append(dict(pool="round1", score=s1))
    attack = r1["json"].get("next_attack")
    avail = [k for k in ["weak", "neighbors", "same_clip", "other_modality", "random"] if len(man["sets"].get(f"break_{k}", [])) >= 8]
    if attack not in avail:
        res["attack_requested"] = attack
        attack = avail[0] if avail else None
    res["attack"] = attack
    sid = r1["session_id"]
    txt2, s2 = "(round 2 was not possible: too few examples)", None
    if attack:
        ex2 = man["sets"][f"break_{attack}"]
        pub, key2 = stage_files(tag, fid, f"break_{attack}", ex2, wd, "r2")
        json.dump(dict(examples=pub), open(os.path.join(wd, "round2.json"), "w"), indent=1)
        r2 = call(wd, PR.TESTER_2.format(result=txt1, n=len(pub), attack=attack), "tester", lp + "_2", ok_pred(len(pub)), resume=sid)
        res["calls"].append(r2)
        if r2["ok"]:
            txt2, s2 = round_result(ex2, key2, r2["json"]["predictions"])
            res["rounds"].append(dict(pool=attack, score=s2))
            sid = r2["session_id"]
            p3 = PR.TESTER_3.format(result=txt2)
        else:
            p3 = PR.TESTER_3.format(result="(round 2 failed; decide from round 1)")
    else:
        p3 = "ROUND 1 RESULT (computed by code)\n" + txt1 + "\n" + PR.TESTER_3.format(result=txt2)
    chk = lambda j: valid_desc(j) and j.get("chosen") in ("A", "B")
    r3 = call(wd, p3, "tester", lp + "_3", chk, resume=sid)
    res["calls"].append(r3)
    res["cost_usd"] = sum(c["cost_usd"] or 0 for c in res["calls"])
    res["violation"] = any(c["violation"] for c in res["calls"])
    if r3["ok"]:
        res.update(ok=True, final=r3["json"])
    else:                                       # fall back to the proposer with the better code-scored accuracy
        tot = {w: np.mean([r["score"][w] for r in res["rounds"]]) for w in "AB"}
        w = "A" if tot["A"] >= tot["B"] else "B"
        res.update(ok=True, final=dict((pa if w == "A" else pb)["json"], chosen=w, revised=False,
                                       tester_notes="tester gave no valid final answer; chosen by code-scored accuracy"))
    json.dump(res, open(out, "w"), indent=1)
    return res


def freeze(tag, fid):
    out = fdir(tag, fid, "label", "frozen.json")
    if os.path.exists(out):
        return json.load(open(out))
    t = json.load(open(fdir(tag, fid, "label", "tester.json")))
    if not t.get("ok") or not t.get("final"):
        return None
    d = t["final"]
    shown = PR.describe(d)
    fr = dict(feature=fid, description=d, shown_to_scorer=shown, sha256=hashlib.sha256(shown.encode()).hexdigest(),
              frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), prompt_hash=PR.PROMPT_HASH)
    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY)          # written once
    with os.fdopen(fd, "w") as f:
        json.dump(fr, f, indent=1)
    return fr


# ------------------------------------------------------------------ scorer

def score(tag, fid, set_name, shown, variant="main"):
    """Blinded scoring of one set with the description text `shown`. variant names the output file."""
    out = fdir(tag, fid, "label", f"{set_name}__{variant}.json")
    if os.path.exists(out):
        return json.load(open(out))
    man = load_manifest(tag, fid)
    exs = man["sets"].get(set_name, [])
    if len(exs) < 8:
        r = dict(ok=False, error="too few examples", n=len(exs))
        json.dump(r, open(out, "w"), indent=1)
        return r
    wd = AG.new_workdir(tag, "w")
    rng = np.random.default_rng([zlib.crc32(f"{fid}|{set_name}|{variant}".encode())])
    pub, key = stage_files(tag, fid, set_name, exs, wd, "q", order=[int(i) for i in rng.permutation(len(exs))])
    json.dump(dict(examples=pub), open(os.path.join(wd, "questions.json"), "w"), indent=1)
    chk = lambda j: isinstance(j, dict) and isinstance(j.get("answers"), list) and len(j["answers"]) >= len(pub)
    r = call(wd, PR.SCORER.format(description=shown, n=len(pub)), "scorer", fdir(tag, fid, "label", "logs", f"{set_name}__{variant}"), chk)
    rows = []
    if r["ok"]:
        got = {a_.get("id"): a_ for a_ in r["json"]["answers"] if isinstance(a_, dict)}
        for qid, i in key.items():
            e = exs[i]; g = got.get(qid)
            rows.append(dict(id=qid, clip=e["clip"], pos=e["pos"], kind=e["kind"], act=e["act"], rel=e["rel"], y=e["act"] > 0,
                             pred=None if g is None else bool(g.get("fires")), p=None if g is None else g.get("p"), pair=e.get("pair")))
    r.update(set=set_name, variant=variant, rows=rows, description_sha256=hashlib.sha256(shown.encode()).hexdigest(), prompt_hash=PR.PROMPT_HASH)
    r.pop("json", None)
    json.dump(r, open(out, "w"), indent=1)
    return r


def run_feature(tag, fid, stages):
    os.makedirs(fdir(tag, fid, "label", "logs"), exist_ok=True)
    t0 = time.time()
    try:
        if "propose" in stages:
            with ThreadPoolExecutor(2) as ex:
                list(ex.map(lambda w: propose(tag, fid, w), "ab"))
        if "test" in stages:
            test(tag, fid)
            freeze(tag, fid)
        if "score" in stages:
            fr = freeze(tag, fid)
            if fr:
                with ThreadPoolExecutor(3) as ex:
                    list(ex.map(lambda s: score(tag, fid, s, fr["shown_to_scorer"]), SCORE_SETS))
        log(f"feature {fid}: stages {stages} done in {time.time() - t0:.0f}s")
        return True
    except UsageLimit as e:
        log(f"feature {fid}: PAUSED, usage limit ({e})")
        return False
    except Exception as e:
        import traceback
        log(f"feature {fid}: FAILED {e!r}\n{traceback.format_exc()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", nargs="*", default=[])
    ap.add_argument("--list", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--stages", nargs="+", default=["propose", "test", "score"])
    a = ap.parse_args()
    feats = list(a.features) + (json.load(open(a.list)) if a.list else [])
    feats = [f for f in feats if os.path.exists(fdir(a.tag, f, "manifest.json"))]
    log(f"{len(feats)} features, prompt hash {PR.PROMPT_HASH[:12]}, models {AG.MODELS}, binary {AG.claude_bin()}")
    while feats:
        LIMIT.update(hit=False, msg="")
        with ThreadPoolExecutor(a.parallel) as ex:
            done = list(ex.map(lambda f: run_feature(a.tag, f, a.stages), feats))
        feats = [f for f, d in zip(feats, done) if d is False]          # only features paused by the usage limit
        if feats:
            log(f"usage limit: {len(feats)} features wait; next try in 15 minutes")
            time.sleep(900)
    log("all done")


if __name__ == "__main__":
    main()
