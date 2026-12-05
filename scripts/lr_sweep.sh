#!/bin/bash
# Learning-rate sweep: 65,536 features, the first 125 shards (4.1M vectors), 2 passes, seed 0.
# 12 runs = {topk, batchtopk} x {per_role, global} x {1e-4, 3e-4, 1e-3}; this script runs one recipe on one GPU.
#   scripts/lr_sweep.sh GPU ARM NORM          e.g.  scripts/lr_sweep.sh 0 batchtopk per_role
# pipeline/sweep_and_pilot.py waits for the 12 runs, evaluates them and picks one rate per recipe.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; LOGS=$($PY -c "from psi_sae import config as C; print(C.LOGS)"); mkdir -p "$LOGS"
for lr in 1e-4 3e-4 1e-3; do
  CUDA_VISIBLE_DEVICES=$1 $PY -u -m psi_sae.sae.train --name "$2_$3_lr$lr" --arm "$2" --norm "$3" --lr $lr --seed 0 \
    --max_shards 125 --epochs 2 --warmup 100 --out sweep > "$LOGS/sweep_$2_$3_lr$lr.log" 2>&1
done
