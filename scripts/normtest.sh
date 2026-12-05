#!/bin/bash
# Normalisation test: global vs per-role input scaling on a 16k TopK SAE, 4,000 clips.
#   scripts/normtest.sh
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
RUNS=$($PY -c "from psi_sae import config as C; print(C.RUNS)"); LOGS=$($PY -c "from psi_sae import config as C; print(C.LOGS)")
mkdir -p "$LOGS"
for job in video_qa:1000 geometry_prediction:1000 counterfactual_simulation:1200 spatial_reasoning:800; do   # 4,000 clips, family quotas
  fam=${job%%:*}; n=${job##*:}; mp=0; [ $fam = geometry_prediction ] && mp=10
  $PY -u -m psi_sae.data.make_fixture --family $fam --n $n --seed 0 --out "$RUNS/normtest/fixture" --max_paths $mp > "$LOGS/nt_fixture_$fam.log" 2>&1 &
done
wait
GPUS=($(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -4 | cut -d, -f1))
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -u -m psi_sae.data.collect_stage --stage normtest --worker $i --nworkers 4 > "$LOGS/nt_collect_$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { echo "collection failed"; exit 1; }; done
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u -m psi_sae.sae.normtest 2>&1 | tee "$LOGS/normtest.log" | tail -25
