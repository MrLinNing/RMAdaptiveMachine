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

"$PYTHON" -u main_mixer_learn_ft.py \
    --lr 0.01 --lora_rank 4 --lora_layers head \
    --save_path "$ROOT/Fig_version_1/run_learn_rram_lora/model.pth" \
    --model_name learn_rram_lora_head_r4 \
    --tsne_save_dir "$ROOT/Fig_version_1/run_learn_rram_lora" \
    "$@" 2>&1 | tee "$LOG_DIR/run_learn_rram_lora.log"
