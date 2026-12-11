#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="python"
LOG_DIR="$ROOT/Log_version_1"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
mkdir -p "$LOG_DIR"

"$PYTHON" -u main_mixer_learn.py \
    --lr 0.01 --gpu_id "${GPU_ID:-0}" \
    --model_name learn_software \
    --save_path "$ROOT/Fig_version_1/run_learn_software/model.pth" \
    --tsne_save_dir "$ROOT/Fig_version_1/run_learn_software" \
    "$@" 2>&1 | tee "$LOG_DIR/run_learn_software.log"
