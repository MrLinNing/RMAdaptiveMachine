#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/Fig_version_1/run_baseline_continual"
LOG_DIR="$ROOT/Log_version_1"
UL_CKPT="$ROOT/Fig_version_1/run_baseline_unlearn/model.pth"
PYTHON="python"
mkdir -p "$OUT" "$LOG_DIR"
cd "$ROOT"
export MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

"$PYTHON" -u main_mixer_baseline_continual_learn.py \
  --gpu_id "${GPU_ID:-0}" --seed 10 --unlearn_class 2 --epochs 200 --lr 0.005 \
  --unlearn_checkpoint "$UL_CKPT" --save_path "$OUT/model.pth" \
  --model_name baseline_continual_class2 \
  --tsne_save_dir "$OUT" \
  2>&1 | tee "$LOG_DIR/run_baseline_continual.log"

grep -E "Namespace|Restored best|Epoch [0-9]+:|Class [0-9]+:|Saved best" \
  "$LOG_DIR/run_baseline_continual.log" > "$OUT/accuracy_summary.txt" || true

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" "$PYTHON" -u revised_V1/scripts/evaluate_baseline_write_noise.py \
  --stage continual --checkpoint "$OUT/model.pth" --output_dir "$OUT" \
  --noise_std_us 1 --runs 100 --seed 10 --gpu_id "${GPU_ID:-0}" \
  2>&1 | tee "$LOG_DIR/run_baseline_continual_write_noise_1us.log"
