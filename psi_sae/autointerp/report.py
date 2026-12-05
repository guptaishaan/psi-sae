"""Final audit report:  python -m psi_sae.autointerp.report --tag <tag>   -> runs/audit/<tag>/AUDIT_REPORT.md and audit_table.json"""
import argparse
import json
import os

import numpy as np

from psi_sae.autointerp import agents as AG
from psi_sae.autointerp import common as A
from psi_sae.autointerp import prompts as PR
from psi_sae.autointerp import score as SC


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(v, d=2):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    tag = a.tag
    sel = jload(A.adir(tag, "selection.json")) or {}
    stable = np.load(A.adir(tag, "stable_other_seeds.npy")) if os.path.exists(A.adir(tag, "stable_other_seeds.npy")) else None
    groups = {}
    for g in ("A", "B", "B2"):
        for r in sel.get(f"group_{g}", []):
            groups[str(r["feature"])] = (g, r)
    base = A.adir(tag, "features")
    rows, cost, tok = [], 0.0, {}
    for fid in sorted(os.listdir(base), key=lambda x: (not x.startswith("P"), x)):
        if not os.path.isdir(os.path.join(base, fid, "label")):
            continue
        g, sr = groups.get(fid, ("planted" if fid.startswith("P") else "other", {}))
        s = SC.feature_score(tag, fid)
        geo = jload(A.adir(tag, "geometry", f"{fid}.json")) or {}
        ab = jload(A.adir(tag, "ablation", f"{fid}.json")) or {}
        fr = jload(os.path.join(base, fid, "label", "frozen.json")) or {}
        ts = jload(os.path.join(base, fid, "label", "tester.json")) or {}
        c = 0.0
        d = os.path.join(base, fid, "label")
        for fn in os.listdir(d):
            if fn.endswith(".json") and fn != "frozen.json":
                r = json.load(open(os.path.join(d, fn)))
                for call in (r.get("calls") or [r]):
                    c += call.get("cost_usd") or 0
                    for k, v in (call.get("tokens") or {}).items():
                        tok[k] = tok.get(k, 0) + v
        cost += c
        det, loc = s["detection"] or {}, s["localisation"] or {}
        desc = fr.get("description", {})
        rows.append(dict(
            feature=fid, group=g, status=s["status"], bal_acc=det.get("bal_acc"), ci=[det.get("ci_lower"), det.get("ci_upper")],
            auc=det.get("auc"), n_pos=det.get("n_pos"), n_neg=det.get("n_neg"), by_kind=det.get("by_kind"),
            loc_bal_acc=loc.get("bal_acc"), loc_status=s.get("localisation_status"), localized_claim=s.get("localized_claim"),
            freq=sr.get("freq"), mass_share=sr.get("mass_share"), rgb_depth=sr.get("rgb-depth"), rgb_flow=sr.get("rgb-flow"),
            position_r2=sr.get("position_r2"), channel_r2=sr.get("channel_r2"),
            seeds_matched=None if stable is None or fid.startswith("P") else int(stable[int(fid)]),
            tester_rounds=[dict(pool=r["pool"], A=r["score"]["A"], B=r["score"]["B"]) for r in ts.get("rounds", [])],
            chosen=desc.get("chosen"), revised=desc.get("revised"), description=desc.get("description"),
            modalities=desc.get("modalities"), token_kinds=desc.get("token_kinds"),
            geometry_claim=geo.get("claim", desc.get("geometry_claim")), geometry_status=geo.get("claim_status"),
            geometry_auc={k: v["auc"] for k, v in (geo.get("auc") or {}).items()},
            ablation=None if ab.get("status") != "ok" else dict(
                effect=ab["effect"], control=ab["control_effect"], ratio=ab["ratio"], p=ab["p_sign"], most_affected=ab["most_affected"],
                predicted=(desc.get("ablation_prediction") or {}).get("most_affected_prediction"),
                prediction_correct=((desc.get("ablation_prediction") or {}).get("most_affected_prediction") == ab["most_affected"])
                if (desc.get("ablation_prediction") or {}).get("most_affected_prediction") in ("rgb", "depth", "flow", "campose", "text", "pointer") else None,
                same_location=ab.get("same_location"), n_clips=ab["n_clips"]),
            cost_usd=c, blinding_violation=s["blinding_violation"]))
    json.dump(rows, open(A.adir(tag, "audit_table.json"), "w"), indent=1)
    sae = jload(A.adir(tag, "sae.json")) or {}
    L = ["# Audit report (auto-interpretability), tag " + tag, "",
         f"- SAE: `{sae.get('run_dir')}` (sha256 {str(sae.get('sae_sha256'))[:12]}), inference threshold {sae.get('threshold')}",
         f"- Agents: proposers and tester {AG.MODELS['proposer']}, blinded scorer {AG.MODELS['scorer']}; prompt hash {PR.PROMPT_HASH[:12]}",
         f"- Validation gate: {json.dumps(SC.GATE)}",
         f"- Agent cost so far: ${cost:.0f}; tokens {json.dumps(tok)}", "",
         "## Deviations from the plan", "",
         "- The two-person human audit of 100 features was skipped (user decision, 2026-12-02).",
         "- Group A is a TARGETED sample (same-patch RGB-geometry links); only group B supports statements about typical features.",
         "- Fewer features than the plan's maximum of 250 per arm; one arm (Matryoshka BatchTopK) audited.",
         "- Dense cutoff 5% and the seed-specific comparison group B2 were set after seeing the index statistics but before any "
         "real feature was labelled (see select_config.json).",
         "- Pictures show each patch decoded on its own (sparse frames cannot be decoded jointly); flow is drawn from the "
         "per-patch coarse vector.", "",
         "## Selection counts", "", "```", json.dumps(sel.get("counts", {}), indent=1), "```", "",
         "## Results by group", "", "| group | features | validated | not validated | insufficient / incomplete | mean bal. acc. | localisation pass | geometry claim pass | ablation > control (p<0.05) |",
         "|---|---|---|---|---|---|---|---|---|"]
    names = dict(A="A: linked RGB-geometry (targeted, seed-stable)", B="B: random seed-stable", B2="B2: random seed-specific", planted="planted controls", other="other")
    for g in ("A", "B", "B2", "planted", "other"):
        R = [r for r in rows if r["group"] == g]
        if not R:
            continue
        ba = [r["bal_acc"] for r in R if r["bal_acc"] is not None]
        geo = [r for r in R if r["geometry_status"] in ("pass", "fail")]
        abl = [r for r in R if r["ablation"]]
        L.append(f"| {names[g]} | {len(R)} | {sum(r['status'] == 'validated' for r in R)} | {sum(r['status'] == 'not_validated' for r in R)} | "
                 f"{sum(r['status'] not in ('validated', 'not_validated') for r in R)} | {fmt(float(np.mean(ba)) if ba else None)} | "
                 f"{sum(r['loc_status'] == 'pass' for r in R)}/{sum(r['loc_status'] in ('pass', 'fail') for r in R)} | "
                 f"{sum(r['geometry_status'] == 'pass' for r in geo)}/{len(geo)} | "
                 f"{sum(r['ablation']['p'] < 0.05 and r['ablation']['effect'] > r['ablation']['control'] for r in abl)}/{len(abl)} |")
    for g in ("A", "B", "B2", "planted", "other"):
        R = [r for r in rows if r["group"] == g]
        if not R:
            continue
        L += ["", f"## Group {names[g]}", "",
              "| feature | status | bal. acc. [95% CI] | loc. | same-patch corr (control) | seeds | geometry claim (status; AUC near / moving) | ablation: extra loss vs control (p), most affected (predicted) | description |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(R, key=lambda r: -(r["bal_acc"] or 0)):
            rd = r["rgb_depth"] or {}
            ab = r["ablation"]
            ga = r["geometry_auc"] or {}
            L.append(f"| {r['feature']} | {r['status']} | {fmt(r['bal_acc'])} [{fmt(r['ci'][0])}, {fmt(r['ci'][1])}] | {fmt(r['loc_bal_acc'])} | "
                     f"{fmt(rd.get('matched'))} ({fmt(rd.get('control'))}) | {'-' if r['seeds_matched'] is None else r['seeds_matched'] + 1}/3 | "
                     f"{r['geometry_claim'] or '-'} ({r['geometry_status'] or '-'}; {fmt(ga.get('near'))} / {fmt(ga.get('moving'))}) | "
                     + ("-" if not ab else f"{fmt(ab['effect'], 3)} vs {fmt(ab['control'], 3)} (p={ab['p']:.2g}), {ab['most_affected']} ({ab['predicted']})")
                     + f" | {(r['description'] or '').replace('|', '/')} |")
    open(A.adir(tag, "AUDIT_REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
