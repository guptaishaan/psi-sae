"""Per-feature statistics from the full-clip index (no Psi model needed).

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.autointerp.stats --tag <tag> --split feature_discovery

Writes runs/audit/<tag>/stats/<split>.pt:
    n_clips, n_pos [cat]                         clips and positions seen (cat = modality x pointer/content)
    clips_fired [F]                              clips (= scenes) in which the feature fires at least once
    fires [F, cat], act_sum [F, cat]             firing counts and summed activation per position category
    max_clip_fires [F], act_max [F]              largest number of firings in one clip; largest activation
    patch[pair] = dict(n, a, b, aa, bb, ab, co)  same-patch sums, matched and shifted control (see sae/patchtest.py)
A patch's activation is the max over its pointer and code tokens. Pairs: rgb-depth, rgb-flow, joined on (x, y, t).
"""
import argparse
import os
import time

import numpy as np
import torch

from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A

dev = "cuda"
PAIRS = [("rgb", "depth"), ("rgb", "flow")]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def patch_table(ann):
    """Patches of the visual elements: DataFrame patch_id -> (x, y, t, modality), and per-position patch row."""
    v = ann[(ann.patch_id >= 0)]
    mod = v.in_modality.map(A.MOD_OF_CLASS)
    v = v[mod.isin(["rgb", "depth", "flow"]).to_numpy()]
    key = v.groupby("patch_id")[["x", "y", "t", "in_modality", "elem_index"]].first()
    key["mod"] = key.in_modality.map(A.MOD_OF_CLASS)
    return v, key


class PairAcc:
    def __init__(self, F):
        self.n = 0
        self.s = {k: torch.zeros(F, device=dev, dtype=torch.float64) for k in ("a", "b", "aa", "bb", "ab", "co")}

    def add(self, a, b):
        a, b = a.double(), b.double()
        self.n += a.shape[0]
        s = self.s
        s["a"] += a.sum(0); s["b"] += b.sum(0); s["aa"] += (a * a).sum(0); s["bb"] += (b * b).sum(0)
        s["ab"] += (a * b).sum(0); s["co"] += ((a > 0) & (b > 0)).sum(0)

    def state(self):
        return dict(n=self.n, **{k: v.cpu() for k, v in self.s.items()})


def corr(st):
    n = st["n"]
    cov = st["ab"] / n - st["a"] * st["b"] / n ** 2
    va, vb = st["aa"] / n - (st["a"] / n) ** 2, st["bb"] / n - (st["b"] / n) ** 2
    ok = (va > 1e-12) & (vb > 1e-12)
    return torch.where(ok, cov / (va.clamp(min=1e-12) * vb.clamp(min=1e-12)).sqrt(), torch.zeros_like(cov))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--n_features", type=int, default=65536)
    a = ap.parse_args()
    F, NC = a.n_features, len(A.CATS)
    d = AC.load_split(a.split)
    samples, ptr = d["samples"], d["pointer_token"]
    clips_fired = torch.zeros(F, dtype=torch.int64, device=dev)
    fires = torch.zeros(F * NC, dtype=torch.int64, device=dev)
    act_sum = torch.zeros(F * NC, dtype=torch.float64, device=dev)
    max_clip = torch.zeros(F, dtype=torch.int64, device=dev)
    act_max = torch.zeros(F, dtype=torch.float32, device=dev)
    n_pos = np.zeros(NC, np.int64)
    acc = {p: dict(matched=PairAcc(F), control=PairAcc(F)) for p in PAIRS}
    rng = np.random.default_rng(1)
    n_clips, n_fire, clip_ids = 0, 0, []
    files = A.block_files(a.tag, a.split)
    for bi, fn in enumerate(files):
        b = A.read_block(fn)
        for ci, pos, cnt, feat, act in A.clip_slices(b):
            ann, valid, cat, role = A.ann_arrays(samples[ci], ptr)
            assert len(pos) == int(valid.sum()) and (pos == np.flatnonzero(valid)).all(), "index does not match the clip"
            n_clips += 1; n_fire += len(feat); clip_ids.append(ci)
            n_pos += np.bincount(cat[pos], minlength=NC)
            row = np.repeat(np.arange(len(pos)), cnt)
            f = torch.from_numpy(feat.astype(np.int64)).to(dev)
            x = torch.from_numpy(act.astype(np.float32)).to(dev)
            c = torch.from_numpy(cat[pos][row].astype(np.int64)).to(dev)
            per = torch.bincount(f, minlength=F)
            clips_fired += per > 0
            max_clip = torch.maximum(max_clip, per)
            fires += torch.bincount(f * NC + c, minlength=F * NC)
            act_sum.index_add_(0, f * NC + c, x.double())
            act_max.index_reduce_(0, f, x, "amax", include_self=True)
            # same-patch test
            v, key = patch_table(ann)
            if key.empty:
                continue
            loc = {m: key[key["mod"] == m].reset_index().drop_duplicates(["x", "y", "t"]).set_index(["x", "y", "t"]).patch_id
                   for m in ("rgb", "depth", "flow")}
            pairs = {}
            for p in PAIRS:
                j = loc[p[0]].to_frame("a").join(loc[p[1]].to_frame("b"), how="inner")
                if len(j) >= 8:
                    pairs[p] = j
            if not pairs:
                continue
            need = np.unique(np.concatenate([np.concatenate([j.a.to_numpy(), j.b.to_numpy()]) for j in pairs.values()]))
            gid = np.full(len(ann), -1, np.int64)             # token position -> patch row
            lut = {pid: i for i, pid in enumerate(need)}
            vv = v[v.patch_id.isin(need)]
            gid[vv.position.to_numpy()] = vv.patch_id.map(lut).to_numpy()
            g = torch.from_numpy(gid[pos][row]).to(dev)
            keep = g >= 0
            P = torch.zeros(len(need) * F, device=dev)
            P.index_reduce_(0, g[keep] * F + f[keep], x[keep], "amax", include_self=True)
            P = P.view(len(need), F)
            for p, j in pairs.items():
                ia = torch.tensor([lut[q] for q in j.a], device=dev); ib = torch.tensor([lut[q] for q in j.b], device=dev)
                acc[p]["matched"].add(P[ia], P[ib])
                acc[p]["control"].add(P[ia], P[ib.roll(int(rng.integers(1, len(j))))])
            del P
        if bi % 5 == 0:
            log(f"{a.split} block {bi + 1}/{len(files)} clips {n_clips} pairs {[acc[p]['matched'].n for p in PAIRS]}")
    out = dict(split=a.split, n_clips=n_clips, clip_ids=np.asarray(clip_ids), n_pos=torch.from_numpy(n_pos), cats=A.CATS,
               n_fire=n_fire, clips_fired=clips_fired.cpu(), fires=fires.view(F, NC).cpu(), act_sum=act_sum.view(F, NC).cpu(),
               max_clip_fires=max_clip.cpu(), act_max=act_max.cpu(),
               patch={"-".join(p): {k: acc[p][k].state() for k in ("matched", "control")} for p in PAIRS})
    os.makedirs(A.adir(a.tag, "stats"), exist_ok=True)
    torch.save(out, A.adir(a.tag, "stats", f"{a.split}.pt"))
    log(f"done: {n_clips} clips, mean L0 {n_fire / max(1, int(n_pos.sum())):.2f}, alive {int((clips_fired > 0).sum())}")


if __name__ == "__main__":
    main()
