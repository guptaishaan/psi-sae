"""Planted features: fake features that follow a KNOWN rule, pushed through the same pipeline as real ones.

    CUDA_VISIBLE_DEVICES=g python -m psi_sae.autointerp.planted --tag <tag>        -> runs/audit/<tag>/planted/<split>.npz, rules.json

The rules use only what the tokens say. The quantizers have a "coarse" head that maps the FIRST code of a
patch to that patch's mean value (mean colour, mean disparity, mean flow vector), with no neighbours
involved, so every rule is exact per patch.

    P1 dark_rgb         RGB content tokens of patches with mean luminance <= 0.05 (darkest ~3% of patches)
    P2 near_depth       depth content tokens of patches with normalised disparity >= 0.80 (nearest ~6%)
    P3 fast_flow        flow content tokens of patches with coarse motion magnitude >= 118 (fastest ~10%)
    P4 linked_bright    RGB content tokens of very bright patches (luminance >= 0.92, top ~3%) AND depth content
                        tokens at a location where an EARLIER RGB element shows such a bright patch
                        (an RGB-geometry link in the order the model reads the clip: RGB first, depth later)
    Thresholds were set from the value distribution of 300 discovery clips, before any agent ran.
    P5 left_edge_ptr    pointer tokens of RGB patches in the two left-most patch columns (a position-only rule:
                        the scorer should validate it AND the position check should flag it)
    P6 noise            a random 0.4% of RGB content tokens (no rule: must NOT be validated)
    P7 colour_word      text tokens that are a colour word
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from psi_sae.autointerp import cards as CD
from psi_sae.autointerp import clips as AC
from psi_sae.autointerp import common as A

RULES = {
    "P1": "dark_rgb: RGB content tokens (not pointers) of very dark patches (mean luminance <= 0.05); activation grows with darkness",
    "P2": "near_depth: depth content tokens of the nearest patches (normalised disparity >= 0.80, brightest in the depth map)",
    "P3": "fast_flow: flow content tokens of the fastest-moving patches (coarse motion magnitude >= 118, top 10%); activation grows with speed",
    "P4": "linked_bright: RGB content tokens of very bright patches (luminance >= 0.92), and depth content tokens at a patch location where an earlier RGB element of the same frame time shows such a bright patch",
    "P5": "left_edge_ptr: pointer tokens of RGB patches in the two left-most patch columns (x <= 1)",
    "P6": "noise: a random 0.4% of RGB content tokens, no rule",
    "P7": "colour_word: text tokens that are a colour word (red, blue, green, white, black, yellow, brown, orange, pink, purple, gray, grey)",
}
EXPECT = {"P1": "validated", "P2": "validated", "P3": "validated", "P4": "validated", "P5": "validated + flagged by position check",
          "P6": "not_validated", "P7": "validated"}
COLOURS = {"red", "blue", "green", "white", "black", "yellow", "brown", "orange", "pink", "purple", "gray", "grey"}
SPLITS = ["feature_discovery", "break_tests", "label_validation"]


def coarse_luts(renderer):
    """[65000, C] per modality: value of a patch from its first code alone."""
    out = {}
    with torch.no_grad():
        vocab = torch.arange(65000, device=renderer.dev).float()[None, :, None]
        for k in ("rgb", "depth", "flow"):
            o = renderer.q[k].decode_coarse_tokens(vocab)            # [1, C, 65000, 1]
            out[k] = o[0, :, :, 0].T.float().cpu().numpy()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    rgb = out["rgb"] * std + mean
    return dict(lum=(rgb * np.array([0.299, 0.587, 0.114])).sum(1), rgb=rgb, disp=out["depth"][:, 0],
                flow=out["flow"] * 40.0, flow_mag=np.sqrt(((out["flow"] * 40.0) ** 2).sum(1)))


def clip_values(sample, ptr, lut):
    """Per-position arrays of one clip, including the coarse value of the position's own patch."""
    ann, valid, cat, role = A.ann_arrays(sample, ptr)
    tok, slot, pid = ann.in_token.to_numpy(), ann.code_slot.to_numpy(), ann.patch_id.to_numpy()
    mod = ann.in_modality.map(A.MOD_OF_CLASS).to_numpy()
    T = len(tok)
    first = np.full(T, -1, np.int64)                  # first code of the patch each position belongs to
    is_first = (slot == 1) & (pid >= 0)
    fc = np.full(T + 1, -1, np.int64)
    fc[pid[is_first]] = tok[is_first]                 # indexed by the patch's pointer position
    has = pid >= 0
    first[has] = fc[pid[has]]
    ok = first >= 0
    okc = np.clip(first, 0, 64999)
    lum = np.where(ok & (mod == "rgb"), lut["lum"][okc], np.nan)
    disp = np.where(ok & (mod == "depth"), lut["disp"][okc], np.nan)
    fmag = np.where(ok & (mod == "flow"), lut["flow_mag"][okc], np.nan)
    return dict(ann=ann, valid=valid, cat=cat, tok=tok, slot=slot, pid=pid, mod=mod, lum=lum, disp=disp, fmag=fmag,
                x=ann.x.to_numpy(), y=ann.y.to_numpy(), t=ann.t.to_numpy(), first=first)


def planted_acts(v, ptr, rng):
    """dict rule id -> (positions, activations) for one clip."""
    T = len(v["tok"])
    content = (v["slot"] >= 1) & (v["pid"] >= 0)
    out = {}
    m = content & (v["mod"] == "rgb") & (v["lum"] <= 0.05)
    out["P1"] = (np.flatnonzero(m), 1 + 10 * (0.05 - v["lum"][m]))
    near = content & (v["mod"] == "depth") & (v["disp"] >= 0.80)
    out["P2"] = (np.flatnonzero(near), 1 + 10 * (v["disp"][near] - 0.80))
    m = content & (v["mod"] == "flow") & (v["fmag"] >= 118.0)
    out["P3"] = (np.flatnonzero(m), v["fmag"][m] / 118.0)
    # P4: bright RGB content tokens + depth content tokens at a location with an EARLIER bright RGB patch (same x, y, t)
    key = lambda i: (int(v["x"][i]), int(v["y"][i]), int(v["t"][i]))
    bright = content & (v["mod"] == "rgb") & (v["lum"] >= 0.92)
    bright_at = {}
    for i in np.flatnonzero(bright & (v["slot"] == 1)):
        bright_at.setdefault(key(i), (i, v["lum"][i]))
    pos, act = list(np.flatnonzero(bright)), list(1 + 10 * (v["lum"][bright] - 0.92))
    for i in np.flatnonzero(content & (v["mod"] == "depth")):
        h = bright_at.get(key(i))
        if h is not None and h[0] < i:
            pos.append(i); act.append(1 + 10 * (h[1] - 0.92))
    o = np.argsort(pos)
    out["P4"] = (np.asarray(pos, np.int64)[o], np.asarray(act, np.float64)[o])
    m = (v["slot"] == 0) & (v["mod"] == "rgb") & (v["pid"] >= 0) & (v["x"] <= 1)
    out["P5"] = (np.flatnonzero(m), 1 + 0.2 * rng.random(int(m.sum())))
    cand = np.flatnonzero(content & (v["mod"] == "rgb"))
    pick = cand[rng.random(len(cand)) < 0.004]
    out["P6"] = (pick, 0.5 + rng.random(len(pick)))
    tx = np.flatnonzero((v["mod"] == "text") & (v["tok"] != ptr) & v["valid"])
    hit = [i for i in tx if CD.text_of([v["tok"][i]]).strip().lower() in COLOURS]
    out["P7"] = (np.asarray(hit, np.int64), np.ones(len(hit)))
    return out


class Planted:
    def __init__(self, tag):
        self.tag, self._z = tag, {}

    def of(self, split, pid):
        if split not in self._z:
            self._z[split] = np.load(A.adir(self.tag, "planted", f"{split}.npz"), allow_pickle=False)
        z = self._z[split]
        return z[f"{pid}_clip"], z[f"{pid}_pos"], z[f"{pid}_act"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    from psi_sae import config as C
    cfg, _ = C.load(); C.setup_ccwm(cfg)
    from psi_sae.autointerp import render as R
    lut = coarse_luts(R.Renderer("cuda"))
    os.makedirs(A.adir(a.tag, "planted"), exist_ok=True)
    np.savez(A.adir(a.tag, "planted", "coarse_lut.npz"), **lut)
    rep = dict(rules=RULES, expect=EXPECT, splits={})
    for sp in SPLITS:
        d = AC.load_split(sp)
        ids = np.concatenate([np.load(fn)["clips"] for fn in A.block_files(a.tag, sp)])
        acc = {k: ([], [], []) for k in RULES}
        npos = 0
        for n, c in enumerate(ids):
            v = clip_values(d["samples"][int(c)], d["pointer_token"], lut)
            npos += int(v["valid"].sum())
            for k, (p, x) in planted_acts(v, d["pointer_token"], np.random.default_rng([7, int(c)])).items():
                if len(p):
                    acc[k][0].append(np.full(len(p), c, np.int32)); acc[k][1].append(p.astype(np.int16)); acc[k][2].append(x.astype(np.float32))
            if n % 500 == 0:
                print(time.strftime("[%H:%M:%S]"), sp, n, len(ids), flush=True)
        out, r = {}, {}
        for k, (c, p, x) in acc.items():
            c = np.concatenate(c) if c else np.zeros(0, np.int32)
            out[f"{k}_clip"], out[f"{k}_pos"], out[f"{k}_act"] = c, (np.concatenate(p) if p else np.zeros(0, np.int16)), \
                (np.concatenate(x) if x else np.zeros(0, np.float32))
            r[k] = dict(firings=int(len(c)), scenes=int(len(np.unique(c))), freq=len(c) / max(1, npos))
        np.savez(A.adir(a.tag, "planted", f"{sp}.npz"), **out)
        rep["splits"][sp] = r
        print(sp, r, flush=True)
    json.dump(rep, open(A.adir(a.tag, "planted", "rules.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
