"""Variance explained by the first N features of the Matryoshka SAE.

    python -m psi_sae.figures.prefix_curve [--out_dir sae2] [--run batchtopk_per_role_lr3e-4_s0] [--out figures]

Reads `ev_per_prefix` of the run from runs/pilot/<out_dir>/eval_batchtopk_per_role.json (written by sae/evaluate.py).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from psi_sae import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="sae2")
    ap.add_argument("--run", default="batchtopk_per_role_lr3e-4_s0")
    ap.add_argument("--out", default=os.path.join(C.REPO, "figures"))
    a = ap.parse_args()
    ev = json.load(open(os.path.join(C.RUNS, "pilot", a.out_dir, "eval_batchtopk_per_role.json")))["runs"][a.run]["heldout"]["ev_per_prefix"]
    n = sorted(int(k) for k in ev); y = [ev[str(k)] for k in n]
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.plot(range(len(n)), y, "-o", color="#0072B2", ms=4.5, lw=1.4)
    for i, v in enumerate(y):
        ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(4, -11), fontsize=7.5)
    gate = C.CONFIG["gates"]["explained_variance"]
    ax.axhline(gate, color="0.35", ls=(0, (4, 3)), lw=0.9)
    ax.text(len(n) - 1, gate + 0.004, f"{gate:.2f} threshold", ha="right", fontsize=8, color="0.3")
    ax.set_xticks(range(len(n))); ax.set_xticklabels([f"{k // 1000}k" for k in n])
    ax.set_xlabel("First N features of the dictionary"); ax.set_ylabel("Variance explained"); ax.set_ylim(gate - 0.02, max(y) + 0.03)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"prefix_curve.{ext}"), dpi=300)
    print({k: round(ev[str(k)], 3) for k in n})


if __name__ == "__main__":
    main()
