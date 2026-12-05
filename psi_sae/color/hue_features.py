"""Which SAE features are hue-selective, and do they also fire on depth tokens?

    python -m psi_sae.color.hue_features --tag m3e4s0 [--seedmatch runs/pilot/sae2/seedmatch_batchtopk_per_role.pt]
        -> runs/audit/<tag>/colour/hue_features.json

Input: the per-feature colour tuning tables of color/feature_tuning.py (run it on the three audit splits first).
A feature's tuning curve is its mean activation per token in each of the 12 hue bins (tokens where it is silent
count as zero). Its preferred hue is the angle of the activation-weighted mean of the bin centres, and R (0..1) is
the length of that mean: 1 = all activation in one hue.

A feature is HUE-SELECTIVE when, on RGB tokens of the discovery split, it
    fires on >= 10% of the tokens of its best hue bin, has >= 200 firings on coloured patches, has R >= 0.5,
    and is at least 3x stronger on its best hue than on any of black / grey / white.
The thresholds were fixed on the discovery split; the label-validation split is used to check that the preferred
hue replicates. The depth columns of the tables hold depth tokens binned by the hue of the earlier RGB patch at
the same location, which gives each feature a second tuning curve "on depth".
"""
import argparse
import json
import os

import numpy as np
import torch

from psi_sae.autointerp import common as A
from psi_sae.color.feature_tuning import NB

HUES = ["red", "orange", "yellow", "chartreuse", "green", "spring", "cyan", "azure", "blue", "violet", "magenta", "rose"]
THETA = np.arange(12) * np.pi / 6
SEL = dict(min_peak_rate=0.10, min_firings=200, min_R=0.5, min_lift_over_grey=3.0, min_depth_tokens=500)


def load(tag, split):
    z = np.load(A.adir(tag, "colour", f"{split}.npz"))
    return z["act_sum"].astype(np.float64), z["fire_n"].astype(np.float64), z["tokens"]


def hue_vector(curve):
    """curve [F, 12] -> complex mean direction per feature (angle = preferred hue, modulus = R)."""
    return (curve * np.exp(1j * THETA)).sum(1) / np.maximum(curve.sum(1), 1e-12)


def stable_in_other_seeds(tag, seedmatch):
    """Per feature: number of other seeds with a one-to-one partner (decoder cosine >= 0.70, activation corr > 0)."""
    sm = torch.load(seedmatch, weights_only=False)
    ref = os.path.basename(json.load(open(A.adir(tag, "sae.json")))["run_dir"])
    n = None
    for k, mt in sm["matches"].items():
        a, b = k.split("|")
        if ref not in (a, b):
            continue
        idx = np.asarray(mt["i" if a == ref else "j"])[np.asarray(mt["act_corr"]) > 0].astype(np.int64)
        n = np.zeros(int(max(idx.max() + 1, 65536)), np.int64) if n is None else n
        n[idx] += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m3e4s0")
    ap.add_argument("--seedmatch", default="", help="seedmatch_<recipe>.pt of the SAE's recipe (adds the seed-stable flag)")
    a = ap.parse_args()
    S, N, tok = load(a.tag, "feature_discovery")
    mean = S / np.maximum(tok, 1)                      # [F, columns]: mean activation per token of each colour bin
    rate = N[:, :NB] / np.maximum(tok[:NB], 1)         # share of a bin's RGB tokens on which the feature fires
    curve = mean[:, :12]
    vec = hue_vector(curve)
    R, pref, peak = np.abs(vec), np.angle(vec) % (2 * np.pi), curve.argmax(1)
    grey = mean[:, 12:15].max(1)
    sel = ((rate[np.arange(len(curve)), peak] >= SEL["min_peak_rate"]) & (N[:, :12].sum(1) >= SEL["min_firings"])
           & (R >= SEL["min_R"]) & (curve.max(1) >= SEL["min_lift_over_grey"] * grey))
    ids = np.flatnonzero(sel)
    print(f"hue-selective features: {len(ids)} of {len(curve)}")
    print("by best hue:", {HUES[b]: int((peak[ids] == b).sum()) for b in range(12)})

    # replication of the preferred hue on held-out scenes
    S2, _, tok2 = load(a.tag, "label_validation")
    vec2 = hue_vector((S2 / np.maximum(tok2, 1))[:, :12])
    shift = np.abs(np.angle(vec[ids] * np.conj(vec2[ids])))
    print(f"held-out split: median shift of the preferred hue {np.degrees(np.median(shift)):.1f} deg, within 30 deg for {(shift < np.pi / 6).mean():.0%}")

    # the same features on depth tokens (all three audit splits pooled, so rare hues have enough tokens)
    parts = [load(a.tag, s) for s in ("feature_discovery", "label_validation", "break_tests")]
    Sa, tka = sum(p[0] for p in parts), sum(p[2] for p in parts)
    ma = Sa / np.maximum(tka, 1)
    rgb, dep = ma[ids, :12], ma[ids, NB:NB + 12]
    ok = tka[NB:NB + 12] >= SEL["min_depth_tokens"]    # hue bins with enough linked depth tokens
    ratio = np.array([dep[i, peak[f]] / rgb[i, peak[f]] if ok[peak[f]] and rgb[i, peak[f]] > 0 else np.nan for i, f in enumerate(ids)])
    corr = np.array([np.corrcoef(rgb[i][ok], dep[i][ok])[0, 1] if dep[i][ok].std() > 0 else np.nan for i in range(len(ids))])
    print(f"fire on depth tokens at a spot that was their hue in RGB: {(dep.max(1) > 0).sum()} of {len(ids)}")
    print(f"depth / RGB activation at the best hue: median {np.nanmedian(ratio):.2f}; "
          f"RGB and depth tuning curves correlate above 0.8 for {(corr > 0.8).sum()} of {np.isfinite(corr).sum()}")

    out = dict(selection=SEL, ids=ids.tolist(), pref_deg=np.degrees(pref[ids]).tolist(), R=R[ids].tolist(), peak=peak[ids].tolist(),
               peak_rate=rate[ids, peak[ids]].tolist(), depth_over_rgb=np.where(np.isfinite(ratio), ratio, -1).tolist(),
               curve_corr=np.where(np.isfinite(corr), corr, -2).tolist())
    if a.seedmatch:
        st = stable_in_other_seeds(a.tag, a.seedmatch)
        out["stable"] = (st[ids] > 0).tolist()
        print(f"seed-stable: {(st[ids] > 0).mean():.1%} of the hue features, {(st > 0).mean():.1%} of all features")
    json.dump(out, open(A.adir(a.tag, "colour", "hue_features.json"), "w"))


if __name__ == "__main__":
    main()
