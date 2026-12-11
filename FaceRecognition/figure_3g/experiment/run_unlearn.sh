#!/bin/bash
set -o pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
export MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Set the log directory path
LOG_DIR="$ROOT/Log_version_1"

# Create log directory if it doesn't exist
if [ ! -d "$LOG_DIR" ]; then
    echo "Creating log directory: $LOG_DIR"
    mkdir -p "$LOG_DIR" || {
        echo "Error: Failed to create log directory $LOG_DIR"
        exit 1
    }
fi


# last_block: 3 LoRA layers; all: original 5 layers; head: output layer only.
# User-selected Epoch 18 (19 updates), forgetting ID 2.
python -u main_mixer_unlearn.py --lr 0.003 --unlearn_class 2 --gpu_id "${GPU_ID:-0}" --epochs 19 \
    --lora_rank 8 --lora_layers last_block \
    --model_name lora_unlearn_class2_r8_lr0p003_epoch18 \
    --save_path $ROOT/Fig_version_1/run_unlearn/model.pth \
    --tsne_save_dir $ROOT/Fig_version_1/run_unlearn \
    "$@" 2>&1 | tee "$LOG_DIR/run_unlearn.log"
