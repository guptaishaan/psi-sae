"""Stage 0: choose the features to audit.

    python -m psi_sae.autointerp.select --tag <tag> [--seedmatch runs/pilot/sae2/seedmatch_....pt]

Hard filters (thresholds from config "audit.select"), all computed from the full-clip index:
    scenes       fires in >= min discovery / break / audit-validation scenes   (else: insufficient_evidence)
    stable       matched (cos >= 0.70) to a feature in >= 2 of 3 seeds, when a seed-match file is given
    not dense    fires on <= max_freq of discovery positions
    not one clip no single discovery clip supplies more than max_clip_share of its firings
    position     a rule that only knows (modality, token slot, x, y) explains < max_position_r2 of the variance
                 of its activation (computed later, for the short-listed features only: autointerp/gather.py --position)
Group A (targeted): RGB-geometry linked features, ranked by the same-patch margin on DISCOVERY data only.
Group B (comparison): random draw from all filter survivors, stratified by frequency and dominant modality.
The audit-validation split is used here only to count scenes (eligibility), never to rank.
"""
import argparse
import json
import os

import numpy as np
import torch

from psi_sae.autointerp import common as A
from psi_sae.autointerp import stats as ST

DEFAULT = dict(min_scenes=dict(feature_discovery=10, break_tests=10, label_validation=30),
               max_freq=0.05, max_clip_share=0.30, max_position_r2=0.5, min_mass_each_side=0.20,
               patch=dict(matched=0.3, margin=0.2, min_cofire=20), dedup_cos=0.5,
               n_group_a=40, n_group_b=40, shortlist_factor=3, seed=0)


def load_stats(tag):
    return {s: torch.load(A.adir(tag, "stats", f"{s}.pt"), weights_only=False)
            for s in ("feature_discovery", "break_tests", "label_validation")}


def base_table(tag, cfg):
    st = load_stats(tag)
    d = st["feature_discovery"]
    F = d["fires"].shape[0]
    fires = d["fires"].double(); tot = fires.sum(1)
    freq = tot / d["n_pos"].sum()
    clip_share = d["max_clip_fires"].double() / tot.clamp(min=1)
    mass = d["act_sum"].double()
    mods = A.MODS
    mm = torch.stack([mass[:, i] + mass[:, i + len(mods)] for i in range(len(mods))], 1)      # content + pointer, per modality
    share = mm / mm.sum(1, keepdim=True).clamp(min=1e-12)
    rgb = share[:, mods.index("rgb")]
    geo = share[:, mods.index("depth")] + share[:, mods.index("flow")] + share[:, mods.index("campose")]
    scenes = {s: st[s]["clips_fired"] for s in st}
    ok_scenes = torch.ones(F, dtype=torch.bool)
    for s, n in cfg["min_scenes"].items():
        ok_scenes &= scenes[s] >= n
    t = dict(F=F, freq=freq, clip_share=clip_share, share=share, rgb=rgb, geo=geo, scenes=scenes, ok_scenes=ok_scenes,
             alive=tot > 0, not_dense=freq <= cfg["max_freq"], not_one_clip=clip_share <= cfg["max_clip_share"])
    for pair, pp in d["patch"].items():
        mc, cc = ST.corr(pp["matched"]), ST.corr(pp["control"])
        co = pp["matched"]["co"]
        t[f"link_{pair}"] = (mc >= cfg["patch"]["matched"]) & (mc - cc >= cfg["patch"]["margin"]) & (co >= cfg["patch"]["min_cofire"])
        t[f"matched_{pair}"], t[f"control_{pair}"], t[f"cofire_{pair}"] = mc, cc, co
        # replication of the same statistic on the break split (reported, not used for ranking)
        bp = st["break_tests"]["patch"][pair]
        t[f"matched_break_{pair}"], t[f"control_break_{pair}"] = ST.corr(bp["matched"]), ST.corr(bp["control"])
    return t


def dedup(order, W, cos_max, n):
    """Greedy: walk `order`, keep a feature unless its decoder direction has cos > cos_max with one already kept."""
    keep = []
    for f in order:
        if keep and float((W[keep] @ W[f]).abs().max()) > cos_max:
            continue
        keep.append(int(f))
        if len(keep) >= n:
            break
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seedmatch", default="")
    ap.add_argument("--final", action="store_true", help="apply the position check to the shortlist and write selection.json")
    a = ap.parse_args()
    if a.final:
        sl = json.load(open(A.adir(a.tag, "selection_shortlist.json")))
        pc = {int(k): v for k, v in json.load(open(A.adir(a.tag, "position_check.json"))).items()}
        cfg = sl["config"]
        out = dict(tag=a.tag, config=cfg, counts=dict(sl["counts"]))
        for g, n in (("A", cfg["n_group_a"]), ("B", cfg["n_group_b"]), ("B2", cfg.get("n_group_b2", 20))):
            rows = sl.get(f"shortlist_{g}", [])
            for r in rows:
                r["position_r2"], r["channel_r2"] = pc[r["feature"]]["position"], pc[r["feature"]]["channel"]
                r["position_only"] = r["position_r2"] >= cfg["max_position_r2"]
            keep = [r for r in rows if not r["position_only"]]
            out[f"group_{g}"] = keep[:n]
            out["counts"][f"shortlist_{g}"] = len(rows)
            out["counts"][f"position_only_in_shortlist_{g}"] = len(rows) - len(keep)
            out["counts"][f"group_{g}"] = len(out[f"group_{g}"])
        json.dump(out, open(A.adir(a.tag, "selection.json"), "w"), indent=1)
        print(json.dumps(out["counts"], indent=1))
        return
    cfg = dict(DEFAULT)
    p = A.adir(a.tag, "select_config.json")
    if os.path.exists(p):
        cfg = json.load(open(p))
    else:
        json.dump(cfg, open(p, "w"), indent=1)
    t = base_table(a.tag, cfg)
    F = t["F"]
    stable = torch.ones(F, dtype=torch.bool); stable_known = False
    if a.seedmatch:
        # reference seed = the first run of the seed-match; a feature is stable when it has a one-to-one partner
        # (decoder cosine >= 0.70, positive activation correlation) in at least ONE other seed = 2 of 3 seeds
        sm = torch.load(a.seedmatch, weights_only=False)
        ref = os.path.basename(json.load(open(A.adir(a.tag, "sae.json")))["run_dir"])
        n_other = torch.zeros(F, dtype=torch.long)
        for k, mt in sm["matches"].items():
            na, nb = k.split("|")
            if na == ref:
                idx = np.asarray(mt["i"])[np.asarray(mt["act_corr"]) > 0]
            elif nb == ref:
                idx = np.asarray(mt["j"])[np.asarray(mt["act_corr"]) > 0]
            else:
                continue
            n_other[torch.from_numpy(idx.astype(np.int64))] += 1
        stable = n_other >= 1
        stable_known = True
    surv_any = t["alive"] & t["ok_scenes"] & t["not_dense"] & t["not_one_clip"]        # all filters except seed stability
    surv = surv_any & stable
    counts = dict(features=F, alive=int(t["alive"].sum()), enough_scenes=int((t["alive"] & t["ok_scenes"]).sum()),
                  insufficient_evidence=int((t["alive"] & ~t["ok_scenes"]).sum()),
                  dense=int((t["alive"] & ~t["not_dense"]).sum()), one_clip=int((t["alive"] & t["ok_scenes"] & ~t["not_one_clip"]).sum()),
                  stable_filter_applied=stable_known, unstable=int((t["alive"] & ~stable).sum()),
                  survivors_before_position_check=int(surv.sum()))
    m, tf, ck, meta = A.load_sae(a.tag, "cpu", calibrate=False)
    W = torch.nn.functional.normalize(m.W_dec.detach().float().cpu(), dim=1)        # [F, d]
    assert W.shape[0] == F
    # ---- group A: linked features, ranked by same-patch margin (discovery only) ----
    both = (t["rgb"] >= cfg["min_mass_each_side"]) & (t["geo"] >= cfg["min_mass_each_side"])
    link = torch.zeros(F, dtype=torch.bool); margin = torch.full((F,), -9.0, dtype=torch.float64)
    for pair in ("rgb-depth", "rgb-flow"):
        mg = t[f"matched_{pair}"] - t[f"control_{pair}"]
        margin = torch.where(t[f"link_{pair}"] & (mg > margin), mg, margin)
        link |= t[f"link_{pair}"]
    candA = surv & both & link
    counts.update(linked_any=int(link.sum()), linked_survivors=int((surv & link).sum()), linked_survivors_both_sides=int(candA.sum()))
    orderA = [int(i) for i in torch.argsort(margin, descending=True) if candA[i]]
    shortA = dedup(orderA, W, cfg["dedup_cos"], cfg["n_group_a"] * cfg["shortlist_factor"])
    # ---- group B: stratified random over all survivors ----
    g = torch.Generator().manual_seed(cfg["seed"])
    fq = t["freq"]; sv = surv.nonzero().flatten()
    q = torch.quantile(fq[sv], torch.tensor([1 / 3, 2 / 3], dtype=fq.dtype)) if len(sv) else torch.zeros(2, dtype=fq.dtype)
    fbin = (fq > q[0]).long() + (fq > q[1]).long()
    dom = torch.where(t["share"].max(1).values >= 0.8, t["share"].argmax(1), torch.full((F,), len(A.MODS)))   # last = mixed
    strata = {}
    for f in sv[torch.randperm(len(sv), generator=g)].tolist():
        strata.setdefault((int(fbin[f]), int(dom[f])), []).append(f)
    shortB, keys = [], sorted(strata)
    while len(shortB) < cfg["n_group_b"] * cfg["shortlist_factor"] and any(strata.values()):
        for k in keys:                                        # round-robin over strata
            if strata[k]:
                shortB.append(strata[k].pop())
    setA = set(shortA)
    shortB = [f for f in shortB if f not in setA]
    # ---- group B2 (comparison, reported separately): random SEED-SPECIFIC features (pass every filter except stability)
    shortB2 = []
    if stable_known:
        un = (surv_any & ~stable).nonzero().flatten()
        shortB2 = un[torch.randperm(len(un), generator=g)][:cfg.get("n_group_b2", 20) * cfg["shortlist_factor"]].tolist()
        counts["seed_specific_survivors"] = int(len(un))

    def row(f):
        r = dict(feature=f, freq=float(t["freq"][f]), clip_share=float(t["clip_share"][f]),
                 scenes={s: int(v[f]) for s, v in t["scenes"].items()},
                 mass_share={mname: round(float(t["share"][f, i]), 4) for i, mname in enumerate(A.MODS)})
        for pair in ("rgb-depth", "rgb-flow"):
            r[pair] = dict(matched=float(t[f"matched_{pair}"][f]), control=float(t[f"control_{pair}"][f]),
                           cofire=int(t[f"cofire_{pair}"][f]), link=bool(t[f"link_{pair}"][f]),
                           matched_break=float(t[f"matched_break_{pair}"][f]), control_break=float(t[f"control_break_{pair}"][f]))
        return r

    out = dict(tag=a.tag, config=cfg, counts=counts, shortlist_A=[row(f) for f in shortA], shortlist_B=[row(f) for f in shortB],
               shortlist_B2=[row(f) for f in shortB2],
               note="shortlists are longer than the groups; the position check (autointerp/gather.py --position) removes "
                    "position-only features and `select.py --final` takes the first n of each list")
    json.dump(out, open(A.adir(a.tag, "selection_shortlist.json"), "w"), indent=1)
    print(json.dumps(counts, indent=1))
    print("shortlist A", len(shortA), "B", len(shortB), "B2", len(shortB2))


if __name__ == "__main__":
    main()
