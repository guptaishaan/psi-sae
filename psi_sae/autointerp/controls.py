"""Controls for the audit pipeline. Thresholds are fixed here before any real feature is scored.

    python -m psi_sae.autointerp.controls --tag <tag> --run --features P1 P2 ... 123 456     run the agent-based controls
    python -m psi_sae.autointerp.controls --tag <tag> --report                              write runs/audit/<tag>/CONTROLS_REPORT.md

1 planted          planted features (autointerp/planted.py) go through the whole pipeline. PASS when every rule feature is
                   validated (balanced accuracy >= 0.75) and the noise feature is not.
2 no description   the scorer scores the same examples with NO description. PASS when mean balanced accuracy is in
                   [0.40, 0.60]: the examples alone do not give the answer away.
  shortcut rules   code-only rules that use nothing but the token's type (modality, pointer/content) or task family,
                   fitted on the proposer's card. Reported per feature; a description should beat them.
3 wrong label      the scorer scores feature X's examples with feature Y's frozen description. PASS when mean
                   balanced accuracy <= 0.60.
4 leakage          no scene or source video in two audit splits; every example comes from its intended split; no
                   scene twice inside a feature's scoring sets; no agent opened a file outside its own folder.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from psi_sae.autointerp import common as A
from psi_sae.autointerp import label as L
from psi_sae.autointerp import prompts as PR
from psi_sae.autointerp import score as SC

THR = dict(planted_bal_acc=0.75, nodesc_lo=0.40, nodesc_hi=0.60, wrong_label_max=0.60)
DET = ["score_det_a", "score_det_b"]


def frozen(tag, fid):
    p = L.fdir(tag, fid, "label", "frozen.json")
    return json.load(open(p)) if os.path.exists(p) else None


def run_controls(tag, feats, parallel):
    feats = [f for f in feats if frozen(tag, f)]
    jobs = []
    for i, f in enumerate(feats):
        other = feats[(i + 1) % len(feats)]
        jobs.append((f, "score_det_a", PR.NO_DESCRIPTION, "nodesc"))
        if other != f:
            for s in DET:
                jobs.append((f, s, frozen(tag, other)["shown_to_scorer"], f"wrong_{other}"))
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(lambda j: L.score(tag, *j), jobs))


def shortcut(tag, fid):
    """Best code-only rule (token type / modality / token kind / task family), fitted on the card, scored on detection."""
    man = L.load_manifest(tag, fid)
    key = {"type": lambda e: (e["meta"]["modality"], e["meta"]["token_kind"].split(" ")[0]),
           "modality": lambda e: e["meta"]["modality"], "kind": lambda e: e["meta"]["token_kind"].split(" ")[0],
           "family": lambda e: e["meta"]["task_family"], "element": lambda e: e["meta"]["element"].rstrip("0123456789")}
    card = man["sets"]["card"]
    det = man["sets"]["score_det_a"] + man["sets"]["score_det_b"]
    if not det:
        return None
    y = np.array([e["act"] > 0 for e in det])
    out = {}
    for name, k in key.items():
        pos = [k(e) for e in card if e["act"] > 0]
        allowed = {v for v in set(pos) if pos.count(v) >= 0.1 * len(pos)}
        out[name] = SC.ba(y, np.array([k(e) in allowed for e in det]))
    best = max(out, key=lambda n: -1 if np.isnan(out[n]) else out[n])
    return dict(rules=out, best=best, best_bal_acc=out[best])


def variant_ba(tag, fid, sets, variant):
    rows, meta = SC.rows_of(tag, fid, sets, variant)
    s = SC.summarize(rows)
    return (s["bal_acc"] if s else None), meta


def report(tag):
    base = A.adir(tag, "features")
    fids = sorted(f for f in os.listdir(base) if os.path.isdir(os.path.join(base, f, "label")))
    lines, verdict = ["# Controls report", "", f"Audit tag: {tag}. Thresholds: {json.dumps(THR)}", ""], {}
    # 1 planted
    lines += ["## 1. Planted features (known rule)", "", "| id | rule | expected | status | det. bal. acc. [95% CI] | localisation | description written by the agents |", "|---|---|---|---|---|---|---|"]
    rules = json.load(open(A.adir(tag, "planted", "rules.json"))) if os.path.exists(A.adir(tag, "planted", "rules.json")) else dict(rules={}, expect={})
    ok1, n1 = True, 0
    for f in fids:
        if not f.startswith("P"):
            continue
        s = SC.feature_score(tag, f)
        d = s["detection"] or {}
        exp = rules["expect"].get(f, "")
        good = (s["status"] == "validated") == exp.startswith("validated") if s["status"] in ("validated", "not_validated") else False
        ok1 &= good; n1 += 1
        l = s["localisation"] or {}
        lines.append(f"| {f} | {rules['rules'].get(f, '')[:90]} | {exp} | {s['status']} {'OK' if good else 'MISMATCH'} | "
                     f"{d.get('bal_acc', float('nan')):.2f} [{d.get('ci_lower', float('nan')):.2f}, {d.get('ci_upper', float('nan')):.2f}] | "
                     f"{l.get('bal_acc', float('nan')):.2f} | {(s.get('description') or '').replace('|', '/')} |")
    verdict["1 planted features"] = ("PASS" if ok1 else "FAIL") if n1 else "NOT RUN"
    # 2 no description + shortcuts
    lines += ["", "## 2. No-description baseline and shortcut rules", "", "| feature | with description | no description | best shortcut rule | shortcut bal. acc. | description beats shortcut by |", "|---|---|---|---|---|---|"]
    nd = []
    for f in fids:
        s = SC.feature_score(tag, f)
        d = s["detection"] or {}
        b, _ = variant_ba(tag, f, ["score_det_a"], "nodesc")
        sh = shortcut(tag, f)
        if b is not None:
            nd.append(b)
        if d:
            lines.append(f"| {f} | {d.get('bal_acc', float('nan')):.2f} | {'-' if b is None else f'{b:.2f}'} | {sh['best'] if sh else '-'} | "
                         f"{sh['best_bal_acc']:.2f} | {d.get('bal_acc', float('nan')) - sh['best_bal_acc']:+.2f} |" if sh else f"| {f} | - | - | - | - | - |")
    m = float(np.mean(nd)) if nd else None
    verdict["2 no-description baseline"] = "NOT RUN" if m is None else f"{'PASS' if THR['nodesc_lo'] <= m <= THR['nodesc_hi'] else 'FAIL'} (mean balanced accuracy {m:.2f} over {len(nd)} features)"
    # 3 wrong label
    lines += ["", "## 3. Wrong label", "", "| feature | scored with description of | bal. acc. (wrong) | bal. acc. (own) |", "|---|---|---|---|"]
    wl = []
    for f in fids:
        d = os.path.join(base, f, "label")
        for fn in sorted(os.listdir(d)):
            if fn.startswith("score_det_a__wrong_"):
                var = fn[len("score_det_a__"):-5]
                b, _ = variant_ba(tag, f, DET, var)
                own = (SC.feature_score(tag, f)["detection"] or {}).get("bal_acc", float("nan"))
                if b is not None:
                    wl.append(b)
                    lines.append(f"| {f} | {var[6:]} | {b:.2f} | {own:.2f} |")
    m = float(np.mean(wl)) if wl else None
    verdict["3 wrong label"] = "NOT RUN" if m is None else f"{'PASS' if m <= THR['wrong_label_max'] else 'FAIL'} (mean balanced accuracy {m:.2f} over {len(wl)} pairs)"
    # 4 leakage
    lk = json.load(open(os.path.join(A.AUDIT, "clips", "leakage_report.json")))
    want = dict(card="feature_discovery", break_="break_tests", score_="label_validation")
    bad_split, dup, viol, n_agents = 0, 0, 0, 0
    for f in fids:
        man = L.load_manifest(tag, f)
        for name, exs in man["sets"].items():
            sp = want["card"] if name == "card" else want["break_"] if name.startswith("break_") else want["score_"]
            bad_split += sum(e["split"] != sp for e in exs)
        sc = [e["clip"] for n_, exs in man["sets"].items() if n_.startswith("score_det") for e in exs]
        loc = [e["clip"] for e in man["sets"].get("score_loc", [])]
        dup += len(sc) - len(set(sc)) + len(set(sc) & set(loc))
        d = os.path.join(base, f, "label")
        for fn in os.listdir(d):
            if fn.endswith(".json") and fn != "frozen.json":
                r = json.load(open(os.path.join(d, fn)))
                for c in (r.get("calls") or [r]):
                    n_agents += 1
                    viol += bool(c.get("violation"))
    ok4 = lk["pass"] and bad_split == 0 and dup == 0 and viol == 0
    lines += ["", "## 4. Split leakage and blinding", "",
              f"- scenes / source videos shared between audit splits: {json.dumps(lk['overlap'])}",
              f"- examples taken from the wrong split: {bad_split}",
              f"- scenes used twice inside one feature's scoring sets: {dup}",
              f"- agent runs that opened (or tried to open) a file outside their own folder: {viol} of {n_agents}"]
    verdict["4 split leakage and blinding"] = "PASS" if ok4 else "FAIL"
    head = ["## Verdicts", ""] + [f"- **{k}**: {v}" for k, v in verdict.items()] + [""]
    out = "\n".join(lines[:4] + head + lines[4:]) + "\n"
    open(A.adir(tag, "CONTROLS_REPORT.md"), "w").write(out)
    json.dump(verdict, open(A.adir(tag, "controls_verdict.json"), "w"), indent=1)
    print("\n".join(head))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--features", nargs="*", default=[])
    ap.add_argument("--parallel", type=int, default=6)
    a = ap.parse_args()
    if a.run:
        run_controls(a.tag, a.features, a.parallel)
    if a.report:
        report(a.tag)


if __name__ == "__main__":
    main()
