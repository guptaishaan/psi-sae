#!/bin/bash
# Autointerp step 1: start one index worker on every GPU with enough free memory (workers share the work by claim files).
#   scripts/index.sh TAG [MIN_FREE_MB] [RUN_DIR]     RUN_DIR (first call only) = the SAE run this tag stands for
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; TAG=$1; MIN=${2:-30000}
LOGS=$($PY -c "from psi_sae import config as C; print(C.LOGS)"); mkdir -p "$LOGS"
[ -n "$3" ] && $PY -c "from psi_sae.autointerp import common as A; A.register_sae('$TAG', '$3')"
for g in $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v m="$MIN" '$2>m{print $1}'); do
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u -m psi_sae.autointerp.index --tag "$TAG" --name "g$g" > "$LOGS/index_${TAG}_g$g.log" 2>&1 &
  echo "started g$g"
done
