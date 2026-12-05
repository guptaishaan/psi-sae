"""Stage 5: statistics of the blinded scores (code only).

    python -m psi_sae.autointerp.score --tag <tag>            -> runs/audit/<tag>/scores.json and a table on stdout

Detection = sets det_a + det_b (one example per scene). A feature is VALIDATED when
    >= 30 firing scenes and >= 30 non-firing scenes were scored,
    balanced accuracy >= 0.75, and the bootstrap 2.5% bound of balanced accuracy is > 0.5.
Localisation = set loc (pairs: a firing token and a non-firing token of the same kind in the same element);
a description that claims to be localized also needs balanced accuracy >= 0.65 there.
An example the scorer did not answer counts as answered wrongly.
"""
import argparse
import json
import os

import numpy as np

from psi_sae.autointerp import common as A

GATE = dict(min_pos=30, min_neg=30, bal_acc=0.75, ci_lower=0.5, loc_bal_acc=0.65, min_loc_pairs=15)


def ba(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if not y.any() or y.all():
        return float("nan")
    return float((p[y].mean() + (~p[~y]).mean()) / 2)


def boot(y, p, n=2000, seed=0):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    rng = np.random.default_rng(seed)
    ip, ineg = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(ip) or not len(ineg):
        return float("nan"), float("nan")
    v = [(p[rng.choice(ip, len(ip))].mean() + (~p[rng.choice(ineg, len(ineg))]).mean()) / 2 for _ in range(n)]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if not y.any() or y.all():
        return float("nan")
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable").astype(float) + 1
    for v in np.unique(s):                                    # average ranks of ties
        m = s == v
        r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def rows_of(tag, fid, sets, variant):
    rows, meta = [], dict(ok=True, cost=0.0, violation=False, missing=0)
    for s in sets:
        p = A.adir(tag, "features", str(fid), "label", f"{s}__{variant}.json")
        if not os.path.exists(p):
            meta["ok"] = False
            continue
        r = json.load(open(p))
        if not r.get("ok"):
            meta["ok"] = meta["ok"] and r.get("error") == "too few examples" and s == "score_loc"
            continue
        meta["cost"] += r.get("cost_usd") or 0
        meta["violation"] |= bool(r.get("violation"))
        rows += r["rows"]
    return rows, meta


def summarize(rows):
    if not rows:
        return None
    y = np.array([r["y"] for r in rows], bool)
    miss = np.array([r["pred"] is None for r in rows])
    pred = np.array([(not r["y"]) if r["pred"] is None else r["pred"] for r in rows], bool)     # unanswered = wrong
    pr = np.array([0.5 if r["p"] is None else float(r["p"]) for r in rows])
    lo, hi = boot(y, pred)
    out = dict(n_pos=int(y.sum()), n_neg=int((~y).sum()), bal_acc=ba(y, pred), ci_lower=lo, ci_upper=hi, auc=auc(y, pr),
               tpr=float(pred[y].mean()) if y.any() else None, tnr=float((~pred[~y]).mean()) if (~y).any() else None,
               unanswered=int(miss.sum()), by_kind={})
    for k in sorted({r["kind"] for r in rows}):
        m = np.array([r["kind"] == k for r in rows])
        out["by_kind"][k] = dict(n=int(m.sum()), correct=float((pred[m] == y[m]).mean()))
    return out


def feature_score(tag, fid, variant="main"):
    det, md = rows_of(tag, fid, ["score_det_a", "score_det_b"], variant)
    loc, ml = rows_of(tag, fid, ["score_loc"], variant)
    fr_p = A.adir(tag, "features", str(fid), "label", "frozen.json")
    fr = json.load(open(fr_p)) if os.path.exists(fr_p) else None
    out = dict(feature=fid, variant=variant, detection=summarize(det), localisation=summarize(loc), complete=md["ok"],
               cost_usd=md["cost"] + ml["cost"], blinding_violation=md["violation"] or ml["violation"])
    d = out["detection"]
    if fr is None:
        out["status"] = "no_description"
    elif d is None or not md["ok"]:
        out["status"] = "scoring_incomplete"
    elif d["n_pos"] < GATE["min_pos"] or d["n_neg"] < GATE["min_neg"]:
        out["status"] = "insufficient_evidence"
    elif d["bal_acc"] >= GATE["bal_acc"] and d["ci_lower"] > GATE["ci_lower"]:
        out["status"] = "validated"
    else:
        out["status"] = "not_validated"
    if fr is not None:
        claims = bool(fr["description"].get("localized"))
        l = out["localisation"]
        out["localized_claim"] = claims
        if l is None or l["n_pos"] < GATE["min_loc_pairs"]:
            out["localisation_status"] = "insufficient_evidence"
        else:
            out["localisation_status"] = "pass" if l["bal_acc"] >= GATE["loc_bal_acc"] else "fail"
        out["description"] = fr["description"].get("description")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", default="main")
    a = ap.parse_args()
    base = A.adir(a.tag, "features")
    res = []
    for fid in sorted(os.listdir(base)):
        if os.path.isdir(os.path.join(base, fid, "label")):
            res.append(feature_score(a.tag, fid, a.variant))
    json.dump(dict(gate=GATE, features=res), open(A.adir(a.tag, f"scores_{a.variant}.json"), "w"), indent=1)
    for r in res:
        d, l = r["detection"] or {}, r["localisation"] or {}
        print(f"{r['feature']:>8} {r['status']:<22} det BA {d.get('bal_acc', float('nan')):.2f} [{d.get('ci_lower', float('nan')):.2f},"
              f"{d.get('ci_upper', float('nan')):.2f}] pos {d.get('n_pos', 0)} neg {d.get('n_neg', 0)} | loc BA {l.get('bal_acc', float('nan')):.2f}"
              f" ({r.get('localisation_status', '-')}) | ${r['cost_usd']:.2f} | {(r.get('description') or '')[:90]}")


if __name__ == "__main__":
    main()
