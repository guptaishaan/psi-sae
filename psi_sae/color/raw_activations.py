"""Raw block-24 activations of colour-tagged tokens (no SAE), from the stored shards.

    python -m psi_sae.color.raw_activations [--tag m3e4s0] [--workers 24]   -> runs/audit/colour_raw.npz

Rows of the three audit splits whose token is an RGB content token (tagged with its own patch's colour bin) or a
depth content token (tagged with the colour bin of the RGB patch at the same location read earlier). Colour bins
as in color/feature_tuning.py. At most CAP rows per (kind, bin) per shard, so the common hues do not swamp the rare ones.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from psi_sae.autointerp import clips as AC
from psi_sae.color import feature_tuning as CO
from psi_sae.autointerp import common as A
from psi_sae.data import loader as PD
from psi_sae import config as C

SPLITS = ["feature_discovery", "break_tests", "label_validation"]
CAP = 60
_G = {}


def extras(s, ptr, rng):
    """Per position: the depth patch's own disparity, x, y, and for depth content tokens the hue bin of ANOTHER
    chromatic RGB patch of the same frame time, at a different location, read earlier (a location control)."""
    from psi_sae.autointerp import planted as PL
    v = PL.clip_values(s, ptr, CO._G["lut"]); T = len(v["tok"])
    okf = v["first"] >= 0
    fc = np.clip(v["first"], 0, 64999)
    fb = np.where(okf, CO._G["lut_bin"][fc], -1)
    disp = np.where(okf & (v["mod"] == "depth"), CO._G["lut"]["disp"][fc], np.nan)
    other = np.full(T, -1, np.int64)
    src = np.flatnonzero((v["slot"] == 1) & (v["mod"] == "rgb") & (v["pid"] >= 0) & okf & (fb >= 0) & (fb < 12))
    dst = np.flatnonzero((v["slot"] >= 1) & (v["pid"] >= 0) & (v["mod"] == "depth"))
    if len(src) and len(dst):
        for t in np.unique(v["t"][dst]):
            sc = src[v["t"][src] == t]; dd = dst[v["t"][dst] == t]
            if len(sc) < 2:
                continue
            c = sc[rng.integers(0, len(sc), len(dd))]
            ok = (c < dd) & ((v["x"][c] != v["x"][dd]) | (v["y"][c] != v["y"][dd]))
            other[dd[ok]] = fb[c[ok]]
    return disp, v["x"], v["y"], other


def work(sh):
    idx = pd.read_parquet(os.path.join(sh[1], sh[2]["index"]), columns=["scene_id", "position", "in_token", "split"])
    keep = np.flatnonzero(idx.split.isin(SPLITS).to_numpy())
    if not len(keep):
        return None
    sub = idx.iloc[keep]
    col = np.full(len(sub), -1, np.int64); bad = 0
    disp = np.full(len(sub), np.nan); px = np.zeros(len(sub), np.int16); py = np.zeros(len(sub), np.int16); other = np.full(len(sub), -1, np.int64)
    for sid, g in sub.groupby("scene_id", sort=False):
        s = _G["by_scene"].get(sid)
        if s is None:
            continue
        c = CO.clip_columns(s, _G["ptr"], CO._G["lut_bin"])
        d_, x_, y_, o_ = extras(s, _G["ptr"], np.random.default_rng(abs(hash(sid)) % (2 ** 31)))
        p = g.position.to_numpy()
        seq = s["seq"].numpy()
        okp = p < len(c)
        same = np.zeros(len(p), bool); same[okp] = seq[p[okp]] == g.in_token.to_numpy()[okp]
        bad += int((~same).sum())
        loc = sub.index.get_indexer(g.index)
        col[loc[same]] = c[p[same]]
        disp[loc[same]], px[loc[same]], py[loc[same]], other[loc[same]] = d_[p[same]], x_[p[same]], y_[p[same]], o_[p[same]]
    good = np.flatnonzero((col >= 0) & (col < 2 * CO.NB))
    rng = np.random.default_rng(sh[0]); pick = []
    for b in np.unique(col[good]):
        r = good[col[good] == b]
        pick.append(r if len(r) <= CAP else rng.choice(r, CAP, replace=False))
    if not pick:
        return None
    pick = np.sort(np.concatenate(pick))
    mm = np.load(os.path.join(sh[1], sh[2]["vectors"]), mmap_mode="r")
    X = np.ascontiguousarray(mm[keep[pick]])
    return X, col[pick], sub.split.to_numpy()[pick], sub.scene_id.to_numpy()[pick], bad, disp[pick], px[pick], py[pick], other[pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m3e4s0", help="audit tag that holds planted/coarse_lut.npz")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    lut = dict(np.load(A.adir(a.tag, "planted", "coarse_lut.npz")))
    by, ptr = {}, None
    for sp in SPLITS:
        d = AC.load_split(sp); ptr = d["pointer_token"]
        for s in d["samples"]:
            by[s["scene_id"]] = s
    CO._G.update(lut=lut, lut_bin=CO.colour_bins(lut["rgb"])[0], words={})
    _G.update(by_scene=by, ptr=ptr)
    shs = PD.list_shards("pilot", None, os.path.join(C.RUNS, "pilot", "shard_list.json"))
    X, col, sp, sc, bad = [], [], [], [], 0
    ex_ = [[], [], [], []]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(work, shs, chunksize=4):
            if r is not None:
                X.append(r[0]); col.append(r[1]); sp.append(r[2]); sc.append(r[3]); bad += r[4]
                for i_ in range(4):
                    ex_[i_].append(r[5 + i_])
    X = np.concatenate(X); col = np.concatenate(col)
    np.savez(os.path.join(A.AUDIT, "colour_raw.npz"), X=X, col=col, split=np.concatenate(sp).astype(str), scene=np.concatenate(sc).astype(str),
             disp=np.concatenate(ex_[0]), x=np.concatenate(ex_[1]), y=np.concatenate(ex_[2]), other=np.concatenate(ex_[3]))
    print("rows", len(col), "token mismatches", bad, "per column", np.bincount(col, minlength=2 * CO.NB).tolist())


if __name__ == "__main__":
    main()
