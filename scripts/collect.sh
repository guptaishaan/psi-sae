#!/bin/bash
# Data collection: sample clips with Psi's dataloader (CPU), then collect block-24 activations
# on NGPU GPUs. Chunk 0 is small so the GPUs start early while the larger chunk 1 is still being sampled.
#   NGPU=4 scripts/collect.sh
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; NGPU=${NGPU:-4}
RUNS=$($PY -c "from psi_sae import config as C; print(C.RUNS)"); LOGS=$($PY -c "from psi_sae import config as C; print(C.LOGS)")
mkdir -p "$RUNS/pilot" "$LOGS"
build() {  # chunk index: one sampler process per task family
  pids=()
  while read -r fam n seed vp; do
    mp=0; [ "$fam" = geometry_prediction ] && mp=$vp
    $PY -u -m psi_sae.data.make_fixture --family "$fam" --n "$n" --seed "$seed" --out "$RUNS/pilot/fixture/chunk$1" --max_paths "$mp" \
      > "$LOGS/fixture_c$1_$fam.log" 2>&1 &
    pids+=($!)
  done < <($PY - "$1" <<'EOF'
import sys
from psi_sae import config as C
cfg, _ = C.load(); ch = cfg["pilot"]["chunks"][int(sys.argv[1])]
for f, n in ch["n"].items(): print(f, n, ch["seed"], cfg["pilot"]["vision_paths"])
EOF
)
  for p in "${pids[@]}"; do wait "$p" || return 1; done
}
collect() {  # chunk index: one worker on each of the NGPU emptiest GPUs
  pids=()
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -"$NGPU" | cut -d, -f1); do
    CUDA_VISIBLE_DEVICES=$g $PY -u -m psi_sae.data.collect --chunk "$1" --name "g$g" > "$LOGS/collect_c$1_g$g.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || return 1; done
}
build 0 || { echo "sampling chunk 0 failed"; exit 1; }
build 1 & B1=$!
collect 0 || { echo "collection chunk 0 failed"; exit 1; }
wait $B1 || { echo "sampling chunk 1 failed"; exit 1; }
collect 1 || { echo "collection chunk 1 failed"; exit 1; }
echo "all collected"
