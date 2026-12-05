"""Same-patch test: which features link RGB and geometry tokens of the same image patch?

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.sae.patchtest --out sweep --runs A B --tag t1 [--clips 300]

Held-out clips (split feature_discovery, chunk-0 fixture) are run through the model; block-24 vectors of
every RGB / depth / flow position are encoded by each SAE. A patch is one (x, y, t) location in one
modality; a feature's activation on a patch is its maximum over the patch's tokens (pointer and codes).
For patches present in both modalities of a pair (rgb-depth, rgb-flow):
    matched  : correlation, over patches, of the activation on the RGB patch and on the geometry patch
               of the SAME location
    control  : the same with the geometry patch taken from a DIFFERENT location of the same clip
               (a random cyclic shift inside the clip)
A feature is a link when matched >= 0.3, matched - control >= 0.2 and it fires on both sides of at least
20 matched pairs. Thresholds are fixed here, before looking at any result.
Report: runs/pilot/<out>/patchtest_<tag>.json (+ .pt with the per-feature statistics)
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from psi_sae import config as C
from psi_sae.data import sampling as K
from psi_sae.data import collect as CP
from psi_sae.sae import evaluate as E
from psi_sae import psi_model as M

dev = "cuda"
ROLES = K.ROLES
PAIRS = [("rgb", "depth"), ("rgb", "flow")]
THR = dict(matched=0.3, margin=0.2, min_cofire=20)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Acc:
    """Running sums for a per-feature Pearson correlation between two activation columns."""

    def __init__(self, F):
        self.n = 0
        self.s = {k: torch.zeros(F, device=dev, dtype=torch.float64) for k in ("a", "b", "aa", "bb", "ab", "co")}

    def add(self, a, b):
        a, b = a.double(), b.double()
        self.n += a.shape[0]
        self.s["a"] += a.sum(0); self.s["b"] += b.sum(0); self.s["aa"] += (a * a).sum(0)
        self.s["bb"] += (b * b).sum(0); self.s["ab"] += (a * b).sum(0); self.s["co"] += ((a > 0) & (b > 0)).sum(0)

    def corr(self):
        n, s = self.n, self.s
        cov = s["ab"] / n - s["a"] * s["b"] / n ** 2
        va, vb = s["aa"] / n - (s["a"] / n) ** 2, s["bb"] / n - (s["b"] / n) ** 2
        ok = (va > 1e-12) & (vb > 1e-12)
        return torch.where(ok, cov / (va.clamp(min=1e-12) * vb.clamp(min=1e-12)).sqrt(), torch.zeros_like(cov))


@torch.no_grad()
def patch_acts(m, tf, h, r, grp, n_grp):
    """Max activation of every feature over the tokens of each patch -> [n_grp, F]."""
    out = torch.zeros(n_grp, m.F, device=dev)
    for i in range(0, len(h), 1024):
        z = E.encode(m, tf.fwd(h[i:i + 1024], r[i:i + 1024]))
        out.index_reduce_(0, grp[i:i + 1024], z.float(), "amax", include_self=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--clips", type=int, default=300)
    a = ap.parse_args()
    cfg, chash = C.load()
    C.setup_ccwm(cfg)
    base = os.path.join(C.RUNS, "pilot", a.out)
    runs = {n: E.load_run(os.path.join(base, n)) for n in a.runs}
    for n, (m, tf, ck) in runs.items():
        if m.arm == "batchtopk":
            thr = json.load(open(os.path.join(base, n, "threshold.json")))["threshold"]
            m.threshold.fill_(thr)
    ptr, held = None, []
    for fn in CP.chunk_files(cfg, 0):
        d = torch.load(fn, weights_only=False); ptr = d["pointer_token"]
        held += [s for s in d["samples"] if s["split"] == "feature_discovery"]
    order = np.random.default_rng(0).permutation(len(held))
    held = [held[i] for i in order][:a.clips]
    model = M.load_model(cfg, dev)
    hook = M.ResidualHook(model, cfg["hook"]["block"])
    acc = {n: {p: dict(matched=Acc(m.F), control=Acc(m.F)) for p in PAIRS} for n, (m, _, _) in runs.items()}
    npairs = {p: 0 for p in PAIRS}; nclips = {p: 0 for p in PAIRS}
    rng = np.random.default_rng(1)
    for ci, s in enumerate(held):
        ann = K.annotate(s, ptr)
        # a patch's modality is the modality of its element; pointer tokens belong to their patch
        ann = ann[(ann.patch_id >= 0)].copy()
        mod = ann.groupby("patch_id").in_modality.agg(lambda v: next((x for x in v if x != "pointer"), "pointer"))
        ann["pmod"] = ann.patch_id.map(mod)
        ann = ann[ann.pmod.isin(["rgb", "depth", "flow"])]
        if ann.empty:
            continue
        key = ann.groupby("patch_id")[["x", "y", "t", "pmod"]].first()
        loc = {m_: key[key.pmod == m_].reset_index().drop_duplicates(["x", "y", "t"]).set_index(["x", "y", "t"]).patch_id
               for m_ in ("rgb", "depth", "flow")}
        pairs = {}
        for p in PAIRS:
            j = loc[p[0]].to_frame("a").join(loc[p[1]].to_frame("b"), how="inner")
            if len(j) >= 8:
                pairs[p] = j
        if not pairs:
            continue
        need = sorted(set(np.concatenate([np.concatenate([j.a.to_numpy(), j.b.to_numpy()]) for j in pairs.values()])))
        gid = {pid: i for i, pid in enumerate(need)}
        rows = ann[ann.patch_id.isin(need)]
        posn = torch.from_numpy(rows.position.to_numpy()).to(dev)
        grp = torch.from_numpy(rows.patch_id.map(gid).to_numpy()).to(dev)
        r = torch.from_numpy(rows.in_role.map({x: i for i, x in enumerate(ROLES)}).to_numpy()).long().to(dev)
        hook.set("capture_stop")
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(s["seq"][None].to(dev).long(), s["pos"][None].to(dev).long(), return_hidden_only=True)
        except M.StopForward:
            pass
        hook.set("off")
        h = hook.captured[posn]
        shifts = {p: int(rng.integers(1, len(j))) for p, j in pairs.items()}
        for n, (m, tf, _) in runs.items():
            P = patch_acts(m, tf, h, r, grp, len(need))
            for p, j in pairs.items():
                ia = torch.tensor([gid[x] for x in j.a], device=dev); ib = torch.tensor([gid[x] for x in j.b], device=dev)
                acc[n][p]["matched"].add(P[ia], P[ib])
                acc[n][p]["control"].add(P[ia], P[ib.roll(shifts[p])])
            del P
        for p, j in pairs.items():
            npairs[p] += len(j); nclips[p] += 1
        if ci % 25 == 0:
            log(f"clip {ci}/{len(held)} pairs {npairs}")
    rep = dict(config_hash=chash, thresholds=THR, clips=len(held), pairs={"-".join(p): npairs[p] for p in PAIRS},
               clips_with_pairs={"-".join(p): nclips[p] for p in PAIRS}, runs={})
    stats = {}
    for n in runs:
        rep["runs"][n] = {}
        for p in PAIRS:
            if npairs[p] == 0:
                continue
            mc, cc = acc[n][p]["matched"].corr(), acc[n][p]["control"].corr()
            co = acc[n][p]["matched"].s["co"]
            link = (mc >= THR["matched"]) & (mc - cc >= THR["margin"]) & (co >= THR["min_cofire"])
            fires_both = co >= THR["min_cofire"]
            top = torch.argsort(torch.where(link, mc - cc, torch.full_like(mc, -9)), descending=True)[:50]
            rep["runs"][n]["-".join(p)] = dict(
                links=int(link.sum()), fires_on_both_sides=int(fires_both.sum()),
                fails_only_control=int((fires_both & (mc >= THR["matched"]) & ~link).sum()),
                median_matched_among_cofiring=float(mc[fires_both].median()) if fires_both.any() else None,
                median_control_among_cofiring=float(cc[fires_both].median()) if fires_both.any() else None,
                top=[dict(feature=int(i), matched=float(mc[i]), control=float(cc[i]), cofire=int(co[i])) for i in top if link[i]])
            stats[(n, "-".join(p))] = dict(matched=mc.float().cpu(), control=cc.float().cpu(), cofire=co.cpu(), link=link.cpu())
            log(n, p, {k: v for k, v in rep["runs"][n]["-".join(p)].items() if k != "top"})
    json.dump(rep, open(os.path.join(base, f"patchtest_{a.tag}.json"), "w"), indent=1)
    torch.save(stats, os.path.join(base, f"patchtest_{a.tag}.pt"))
    log("done")


if __name__ == "__main__":
    main()
