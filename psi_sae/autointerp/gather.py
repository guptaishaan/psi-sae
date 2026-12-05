"""Collect every firing of a set of features from the index, and the position-only check.

    python -m psi_sae.autointerp.gather --tag <tag> --features shortlist|final|<json list file> [--neighbors 32] [--position]

Writes runs/audit/<tag>/firings/<split>.npz:   feature [N] int32, clip [N] int32, pos [N] int16, act [N] float32
(sorted by feature), runs/audit/<tag>/neighbors.json (decoder neighbours), and with --position
runs/audit/<tag>/position_check.json: for each feature the share of activation variance explained by a
rule that only knows (modality, token slot, x, y) of a position ("position") and one that only knows
(modality, token slot) ("channel"). Cell means are fitted on half of the discovery clips and scored on the
other half, so many small cells cannot inflate the number.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A

SPLITS = ["feature_discovery", "break_tests", "label_validation"]


def _scan(args):
    fn, sel = args
    b = A.read_block(fn)
    lut = np.zeros(65536, bool); lut[sel] = True
    out = []
    for ci, pos, cnt, feat, act in A.clip_slices(b):
        k = lut[feat]
        if k.any():
            row = np.repeat(np.arange(len(pos)), cnt)[k]
            out.append((feat[k].astype(np.int32), np.full(int(k.sum()), ci, np.int32), pos[row], act[k].astype(np.float32)))
    if not out:
        return tuple(np.zeros(0, t) for t in (np.int32, np.int32, np.int16, np.float32))
    return tuple(np.concatenate(x) for x in zip(*out))


def gather(tag, split, feats, workers=16, full=None, cap=4000, seed=0):
    """All firings of the features in `full`; for the other features (decoder neighbours, used only to draw
    hard negatives) a random sample of at most `cap` firings each."""
    files = A.block_files(tag, split)
    sel = np.asarray(sorted(set(int(f) for f in feats)))
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_scan, [(fn, sel) for fn in files], chunksize=2))
    f, c, p, a = (np.concatenate(x) for x in zip(*parts))
    if full is not None:
        is_full = np.isin(f, np.asarray(sorted(full)))
        rng = np.random.default_rng(seed)
        r = rng.random(len(f))
        n = np.bincount(f, minlength=65536)[f]
        keep = is_full | (r < cap / np.maximum(n, 1))
        f, c, p, a = f[keep], c[keep], p[keep], a[keep]
    o = np.lexsort((p, c, f))
    return f[o], c[o], p[o], a[o]


class Firings:
    """Firings of the gathered features in one split."""

    def __init__(self, tag, split):
        z = np.load(A.adir(tag, "firings", f"{split}.npz"))
        self.f, self.c, self.p, self.a = z["feature"], z["clip"], z["pos"], z["act"]
        self.have = set(z["features"].tolist())

    def of(self, feat):
        if feat not in self.have:
            raise KeyError(f"feature {feat} was not gathered")
        lo, hi = np.searchsorted(self.f, feat), np.searchsorted(self.f, feat + 1)
        return self.c[lo:hi], self.p[lo:hi], self.a[lo:hi]


def neighbors(tag, feats, k):
    m, tf, ck, meta = A.load_sae(tag, "cpu", calibrate=False)
    W = torch.nn.functional.normalize(m.W_dec.detach().float(), dim=1)
    out = {}
    for f in feats:
        cs = W @ W[f]
        cs[f] = -2
        top = torch.topk(cs, k)
        out[int(f)] = [[int(i), round(float(v), 4)] for v, i in zip(top.values, top.indices)]
    return out


def position_check(tag, feats, of=None):
    """Split-half R^2 of two position-only rules, on discovery clips. `of(feature) -> (clip, pos, act)` replaces
    the gathered firings (used for the planted features)."""
    split = "feature_discovery"
    d = AC.load_split(split)
    st = torch.load(A.adir(tag, "stats", f"{split}.pt"), weights_only=False)
    fr = Firings(tag, split) if of is None else None
    of = of or (lambda f: fr.of(int(f)))
    clip_ids = st["clip_ids"]
    half = {int(c): i % 2 for i, c in enumerate(clip_ids)}
    # cell ids of every valid position of every indexed clip
    keys, lut = {}, {}
    cell_pos, cell_chan, clip_of, off = [], [], [], {}
    n = 0
    for c in clip_ids:
        ann, valid, cat, role = A.ann_arrays(d["samples"][int(c)], d["pointer_token"])
        p = np.flatnonzero(valid)
        slot = np.clip(ann.code_slot.to_numpy()[p], -1, 8) + 1
        chan = cat[p].astype(np.int64) * 16 + slot
        cell = chan * 4096 + ann.x.to_numpy()[p].astype(np.int64) * 64 + ann.y.to_numpy()[p].astype(np.int64)
        full = np.full(len(ann), -1, np.int64); full[p] = np.arange(len(p)) + n
        off[int(c)] = full
        cell_pos.append(cell); cell_chan.append(chan); clip_of.append(np.full(len(p), half[int(c)], np.int8))
        n += len(p)
    cell_pos, cell_chan, hf = np.concatenate(cell_pos), np.concatenate(cell_chan), np.concatenate(clip_of)
    out = {}
    inv_of = {name: np.unique(cell, return_inverse=True) for name, cell in (("position", cell_pos), ("channel", cell_chan))}
    for f in feats:
        c, p, a = of(f)
        keep = np.isin(c, clip_ids); c, p, a = c[keep], p[keep], a[keep]
        o = np.argsort(c, kind="stable"); c, p, a = c[o], p[o], a[o]
        y = np.zeros(n, np.float32)
        if len(c):                                              # c is sorted: one slice per clip
            u, start = np.unique(c, return_index=True)
            for cl, lo, hi in zip(u, start, np.r_[start[1:], len(c)]):
                y[off[int(cl)][p[lo:hi].astype(np.int64)]] = a[lo:hi]
        res = {}
        for name, cell in (("position", cell_pos), ("channel", cell_chan)):
            r2 = []
            for fit in (0, 1):
                u, inv = inv_of[name]
                tr = hf == fit
                s = np.bincount(inv[tr], weights=y[tr], minlength=len(u)); k = np.bincount(inv[tr], minlength=len(u))
                pred = (s / np.maximum(k, 1))[inv[~tr]]
                yt = y[~tr]
                sst = float(((yt - yt.mean()) ** 2).sum())
                r2.append(1 - float(((yt - pred) ** 2).sum()) / sst if sst > 0 else 0.0)
            res[name] = float(np.mean(r2))
        out[f if isinstance(f, str) else int(f)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--neighbors", type=int, default=0)
    ap.add_argument("--position", action="store_true")
    ap.add_argument("--position_only", action="store_true", help="firings are already gathered; only run the position check")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    a = ap.parse_args()
    if a.features == "planted":
        from psi_sae.autointerp import planted as PL
        pl = PL.Planted(a.tag)
        ids = sorted(json.load(open(A.adir(a.tag, "planted", "rules.json")))["rules"])
        pc = position_check(a.tag, ids, of=lambda f: pl.of("feature_discovery", f))
        json.dump(pc, open(A.adir(a.tag, "position_check_planted.json"), "w"), indent=1)
        print(json.dumps(pc, indent=1))
        return
    if a.features == "shortlist":
        s = json.load(open(A.adir(a.tag, "selection_shortlist.json")))
        feats = [r["feature"] for r in s["shortlist_A"] + s["shortlist_B"] + s.get("shortlist_B2", [])]
    elif a.features == "final":
        s = json.load(open(A.adir(a.tag, "selection.json")))
        feats = [r["feature"] for r in s["group_A"] + s["group_B"] + s.get("group_B2", [])]
    else:
        feats = json.load(open(a.features))
    allf = set(feats)
    if a.position_only:
        pc = position_check(a.tag, feats)
        json.dump(pc, open(A.adir(a.tag, "position_check.json"), "w"), indent=1)
        print("position check done", len(pc))
        return
    if a.neighbors:
        nb = neighbors(a.tag, feats, a.neighbors)
        json.dump(nb, open(A.adir(a.tag, "neighbors.json"), "w"))
        for v in nb.values():
            allf |= {i for i, _ in v}
    os.makedirs(A.adir(a.tag, "firings"), exist_ok=True)
    for sp in a.splits:
        f, c, p, x = gather(a.tag, sp, allf, full=set(int(v) for v in feats))
        np.savez(A.adir(a.tag, "firings", f"{sp}.npz"), feature=f, clip=c, pos=p, act=x, features=np.asarray(sorted(allf)),
                 full=np.asarray(sorted(int(v) for v in feats)))
        print(sp, len(f), "firings of", len(allf), "features", flush=True)
    if a.position:
        pc = position_check(a.tag, feats)
        json.dump(pc, open(A.adir(a.tag, "position_check.json"), "w"), indent=1)
        print("position check done", len(pc))


if __name__ == "__main__":
    main()
