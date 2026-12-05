#!/bin/bash
# The 16,384-feature pilot SAE: same recipe and data as the 65k SAE, one pass, 3 seeds.
#   scripts/pilot_16k.sh GPU [EPOCHS]       EPOCHS=8 gives the longer-training diagnostic (output: sae16k_e8)
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; EP=${2:-1}; OUT=sae16k; [ "$EP" != 1 ] && OUT=sae16k_e$EP
SL=$($PY -c "from psi_sae import config as C; print(C.RUNS)")/pilot/shard_list.json
R=()
for s in 0 1 2; do
  n=batchtopk_per_role_lr3e-4_s$s; R+=("$n")
  CUDA_VISIBLE_DEVICES=$1 $PY -u -m psi_sae.sae.train --name $n --arm batchtopk --norm per_role --lr 3e-4 --seed $s \
    --n_features 16384 --epochs "$EP" --shard_list "$SL" --out $OUT
done
CUDA_VISIBLE_DEVICES=$1 $PY -u -m psi_sae.sae.evaluate --out $OUT --runs "${R[@]}" --tag batchtopk_per_role --splice_clips 100 --shard_list "$SL"
CUDA_VISIBLE_DEVICES=$1 $PY -u -m psi_sae.sae.seedmatch --out $OUT --runs "${R[@]}" --tag batchtopk_per_role --shard_list "$SL"
