"""Two colour figures: the hue ring in the raw activations, and the hue-selective SAE features on the colour wheel.

    python -m psi_sae.figures.colour_wheels [--tag m3e4s0] [--out figures]     -> hue_ring.png/.pdf, hue_features.png/.pdf

Reads runs/audit/colour_raw_analysis.json (color/hue_ring.py) and runs/audit/<tag>/colour/hue_features.json
(color/hue_features.py).
"""
import argparse
import colorsys
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from psi_sae import config as C
from psi_sae.color.hue_features import HUES


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)


def hue_ring(out):
    r = json.load(open(os.path.join(C.RUNS, "audit", "colour_raw_analysis.json")))["ring_rgb"]
    pc = np.array(r["pc"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(np.r_[pc[:, 0], pc[0, 0]], np.r_[pc[:, 1], pc[0, 1]], color="#999", lw=1, zorder=1)
    ax.scatter(pc[:, 0], pc[:, 1], c=[colorsys.hsv_to_rgb(i / 12, 0.85, 0.9) for i in range(12)], s=170, edgecolor="k", zorder=2)
    for i, h in enumerate(HUES):
        ax.annotate(h, pc[i, :2], textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax.set_xlabel(f"PC1 ({100 * r['ev'][0]:.0f}% of hue variance)"); ax.set_ylabel(f"PC2 ({100 * r['ev'][1]:.0f}%)")
    ax.set_title("RGB tokens: mean activation per hue of the patch", fontsize=9)
    ax.set_aspect("equal", "datalim"); ax.margins(0.25)
    fig.tight_layout(); save(fig, out, "hue_ring")


def hue_features(tag, out):
    h = json.load(open(os.path.join(C.RUNS, "audit", tag, "colour", "hue_features.json")))
    pref = np.radians(h["pref_deg"]); ratio = np.array(h["depth_over_rgb"]); stable = h.get("stable", [False] * len(pref))
    seen, radius = {}, []
    for s in (np.degrees(pref) // 10).astype(int):      # features in the same 10-degree slot are stacked outwards
        seen[s] = seen.get(s, 0) + 1; radius.append(1 + 0.13 * (seen[s] - 1))
    fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw=dict(projection="polar"))
    ax.scatter(pref, radius, c=[colorsys.hsv_to_rgb((p / (2 * np.pi)) % 1, 0.85, 0.9) for p in pref],
               s=[40 + 160 * min(max(q, 0), 1) for q in ratio], edgecolor=["k" if s else "#bbb" for s in stable], linewidth=1.4)
    ax.set_yticks([]); ax.set_ylim(0, 2.1); ax.set_xticks(np.radians(np.arange(0, 360, 30))); ax.set_xticklabels(HUES, fontsize=8)
    ax.set_title(f"{len(pref)} hue-selective SAE features by preferred hue\n(larger = stronger on depth tokens; black edge = seed-stable)", fontsize=9)
    fig.tight_layout(); save(fig, out, "hue_features")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m3e4s0")
    ap.add_argument("--out", default=os.path.join(C.REPO, "figures"))
    a = ap.parse_args()
    hue_ring(a.out); hue_features(a.tag, a.out)
