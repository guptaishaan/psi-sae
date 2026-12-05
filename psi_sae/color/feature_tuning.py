"""Colour tuning of every SAE feature, from the full-clip index (CPU only, no agents).

    python -m psi_sae.color.feature_tuning --tag <tag> --split feature_discovery [--workers 16]
        -> runs/audit/<tag>/colour/<split>.npz

For every feature: summed activation and firing count in each colour bin, for three kinds of token
    rgb     RGB content tokens, binned by the mean colour of their OWN patch
    depth   depth content tokens, binned by the mean colour of the RGB patch at the same (x, y, t)
            that the model read EARLIER in the clip (the linked colour)
    text    text tokens that are a colour word, one bin per word
The mean colour of a patch comes from its first code alone (the quantizer's coarse head, see autointerp/planted.py),
so it is exact per patch and uses nothing but the tokens.

Colour bins (HSV of the mean patch colour):
    0..11   hue, 30 degrees each, centred on 0 (red), 30 (orange), 60 (yellow) ... 330 (rose);
            only patches with saturation >= SAT and value >= VAL
    12 black (value < 0.2), 13 grey, 14 white (value > 0.8): only patches with saturation < GREY_SAT
    other patches (weakly coloured) are left out.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from psi_sae.autointerp import cards as CD
from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A
from psi_sae.autointerp import planted as PL

SAT, VAL, GREY_SAT = 0.30, 0.25, 0.12
NB = 15
WORDS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
ALIAS = {"grey": "gray", "violet": "purple"}
NCOL = 2 * NB + len(WORDS)
F = 65536
_G = {}


def colour_bins(rgb):
    """[N, 3] in 0..1 -> bin id per row (-1 = left out), plus hue, sat, val."""
    rgb = np.clip(rgb, 0, 1)
    mx, mn = rgb.max(1), rgb.min(1)
    v, c = mx, mx - mn
    s = np.where(mx > 0, c / np.maximum(mx, 1e-9), 0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cc = np.maximum(c, 1e-9)
    h = np.where(mx == r, ((g - b) / cc) % 6, np.where(mx == g, (b - r) / cc + 2, (r - g) / cc + 4)) / 6.0
    h = np.where(c > 0, h, 0.0)
    out = np.full(len(rgb), -1, np.int64)
    chrom = (s >= SAT) & (v >= VAL)
    out[chrom] = np.round(h[chrom] * 12).astype(np.int64) % 12
    grey = s < GREY_SAT
    out[grey & (v < 0.2)] = 12
    out[grey & (v >= 0.2) & (v <= 0.8)] = 13
    out[grey & (v > 0.8)] = 14
    return out, h, s, v


def word_id(tok, cache):
    if tok not in cache:
        w = CD.text_of([tok]).strip().lower()
        w = ALIAS.get(w, w)
        cache[tok] = WORDS.index(w) if w in WORDS else -1
    return cache[tok]


def clip_columns(sample, ptr, lut_bin):
    """Column (0..NCOL-1, or -1) of every position of one clip."""
    v = PL.clip_values(sample, ptr, _G["lut"])
    T = len(v["tok"])
    col = np.full(T, -1, np.int64)
    content = (v["slot"] >= 1) & (v["pid"] >= 0)
    okf = v["first"] >= 0
    fb = np.where(okf, lut_bin[np.clip(v["first"], 0, 64999)], -1)
    m = content & (v["mod"] == "rgb")
    col[m] = fb[m]
    # linked colour: RGB patch at the same (x, y, t), read earlier
    key = (v["t"].astype(np.int64) << 20) | (v["y"].astype(np.int64) << 10) | v["x"].astype(np.int64)
    src = np.flatnonzero((v["slot"] == 1) & (v["mod"] == "rgb") & (v["pid"] >= 0) & okf)
    dst = np.flatnonzero(content & (v["mod"] == "depth"))
    if len(src) and len(dst):
        o = np.argsort(key[src], kind="stable")          # stable: earliest position first within a key
        ks, ps = key[src][o], src[o]
        j = np.searchsorted(ks, key[dst], side="left")
        j = np.clip(j, 0, len(ks) - 1)
        hit = (ks[j] == key[dst]) & (ps[j] < dst)
        b = fb[ps[j]]
        good = hit & (b >= 0)
        col[dst[good]] = NB + b[good]
    tx = np.flatnonzero((v["mod"] == "text") & (v["tok"] != ptr) & v["valid"])
    for i in tx:
        w = word_id(int(v["tok"][i]), _G["words"])
        if w >= 0:
            col[i] = 2 * NB + w
    return col


def scan(fn):
    b = A.read_block(fn)
    S = np.zeros(F * NCOL); N = np.zeros(F * NCOL); tok = np.zeros(NCOL)
    samples, ptr = _G["samples"], _G["ptr"]
    for ci, pos, cnt, feat, act in A.clip_slices(b):
        col = clip_columns(samples[ci], ptr, _G["lut_bin"])
        pc = col[pos.astype(np.int64)]
        tok += np.bincount(pc[pc >= 0], minlength=NCOL)
        fc = np.repeat(pc, cnt)
        k = fc >= 0
        if k.any():
            idx = feat[k].astype(np.int64) * NCOL + fc[k]
            S += np.bincount(idx, weights=act[k].astype(np.float64), minlength=F * NCOL)
            N += np.bincount(idx, minlength=F * NCOL)
    return S, N, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="feature_discovery")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    lut = dict(np.load(A.adir(a.tag, "planted", "coarse_lut.npz")))
    lut_bin, h, s, v = colour_bins(lut["rgb"])
    d = AC.load_split(a.split)
    _G.update(lut=lut, lut_bin=lut_bin, samples=d["samples"], ptr=d["pointer_token"], words={})
    files = A.block_files(a.tag, a.split)
    S = np.zeros(F * NCOL); N = np.zeros(F * NCOL); tok = np.zeros(NCOL)
    with ProcessPoolExecutor(a.workers) as ex:
        for s_, n_, t_ in ex.map(scan, files):
            S += s_; N += n_; tok += t_
    os.makedirs(A.adir(a.tag, "colour"), exist_ok=True)
    np.savez(A.adir(a.tag, "colour", f"{a.split}.npz"), act_sum=S.reshape(F, NCOL).astype(np.float32),
             fire_n=N.reshape(F, NCOL).astype(np.int32), tokens=tok, words=np.array(WORDS),
             sat=SAT, val=VAL, grey_sat=GREY_SAT)
    print(a.split, "blocks", len(files), "tokens per column", tok.astype(int).tolist())


if __name__ == "__main__":
    main()
