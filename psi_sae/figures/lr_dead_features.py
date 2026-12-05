"""Dead features after a full training pass, at two peak learning rates. One marker per run.

    python -m psi_sae.figures.lr_dead_features [--out figures]      -> lr_dead_features.png / .pdf

Reads runs/pilot/gate_report.json (the 12 runs at 1e-3) and runs/pilot/retrain_gate_report.json (the runs at 3e-4).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from psi_sae import config as C

RECIPES = [("topk_per_role", "TopK, per-role", "#D55E00", "o"), ("topk_global", "TopK, global", "#E69F00", "^"),
           ("batchtopk_per_role", "BatchTopK, per-role", "#0072B2", "s"), ("batchtopk_global", "BatchTopK, global", "#009E73", "D")]
LRS = ["3e-4", "1e-3"]


def dead_by_recipe():
    P = os.path.join(C.RUNS, "pilot")
    dead = {}
    for r in json.load(open(os.path.join(P, "gate_report.json")))["runs"]:
        dead.setdefault((r["run"].rsplit("_s", 1)[0], "1e-3"), []).append(100 * r["dead"])
    for r in json.load(open(os.path.join(P, "retrain_gate_report.json")))["runs"]:
        recipe, lr = r["run"].split("_lr")[0], r["run"].split("_lr")[1].split("_s")[0]
        if lr == "3e-4":
            dead.setdefault((recipe, lr), []).append(100 * r["dead"])
    return dead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.REPO, "figures"))
    a = ap.parse_args()
    dead = dead_by_recipe()
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    for (rec, lab, c, m), o in zip(RECIPES, np.linspace(-0.15, 0.15, len(RECIPES))):
        for i, lr in enumerate(LRS):
            v = dead.get((rec, lr))
            if v:
                ax.scatter([i + o] * len(v), v, s=34, marker=m, color=c, edgecolor="white", linewidth=0.5, zorder=3,
                           label=lab if (i == 0 or rec == "batchtopk_global") else None)
    ax.axhline(20, color="0.35", ls=(0, (4, 3)), lw=0.9, zorder=1)
    ax.text(1.42, 21, "20% limit", ha="right", va="bottom", fontsize=8, color="0.3")
    ax.set_xticks([0, 1]); ax.set_xticklabels([r"$3\times10^{-4}$", r"$10^{-3}$"]); ax.set_xlim(-0.4, 1.45)
    ax.set_xlabel("Learning rate"); ax.set_ylabel("Dead features (%)"); ax.set_ylim(-1.5, 50)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", handletextpad=0.3)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"lr_dead_features.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
