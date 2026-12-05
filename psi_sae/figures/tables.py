"""Two result tables printed as markdown: held-out metrics of the 65k SAEs, and the validated features.

    python -m psi_sae.figures.tables [--tag m3e4s0]

SAE table: every seed of each recipe in runs/pilot/retrain_gate_report.json (pipeline/retrain.py).
Feature table: features of Group A in runs/audit/<tag>/scores_main.json (autointerp/score.py) with the frozen description.
"""
import argparse
import json
import os

from psi_sae import config as C


def table3():
    rep = json.load(open(os.path.join(C.RUNS, "pilot", "retrain_gate_report.json")))
    print("| SAE (lr 3e-4) | seed | Var. explained | Dead | Active per token | CE recovery | CE recovery (text) |\n|---|---|---|---|---|---|---|")
    for r in rep["runs"]:
        if "_lr3e-4_" in r["run"]:
            print(f"| {r['run'].split('_lr')[0]} | {r['run'][-1]} | {r['ev']:.3f} | {100 * r['dead']:.1f}% | {r['l0']:.1f} | {r['ce']:.3f} | {r['ce_by_role']['text']:.3f} |")
    print("\nEV by token role, Matryoshka BatchTopK seed 0:", {k: round(v, 2) for k, v in rep["runs"][0]["ev_by_role"].items()})


def table4(tag):
    d = os.path.join(C.RUNS, "audit", tag)
    sel = json.load(open(os.path.join(d, "selection.json")))
    group_a = [r["feature"] for r in sel["group_A"]]
    sc = {str(f["feature"]): f for f in json.load(open(os.path.join(d, "scores_main.json")))["features"]}
    desc = {}
    if os.path.exists(os.path.join(d, "frozen_descriptions.json")):
        desc = json.load(open(os.path.join(d, "frozen_descriptions.json")))
    rows = [sc[str(f)] for f in group_a if str(f) in sc]
    val = sorted((r for r in rows if r["status"] == "validated"), key=lambda r: -r["detection"]["bal_acc"])
    print(f"\nGroup A: {len(rows)} features scored, {len(val)} validated, mean balanced accuracy "
          f"{sum(r['detection']['bal_acc'] for r in rows) / len(rows):.2f}\n\n| Feature | Score | Frozen description |\n|---|---|---|")
    for r in val:
        print(f"| {r['feature']} | {r['detection']['bal_acc']:.2f} | {desc.get(str(r['feature']), '')} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m3e4s0")
    a = ap.parse_args()
    table3(); table4(a.tag)
