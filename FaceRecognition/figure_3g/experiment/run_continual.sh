#!/bin/bash
set -o pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
# From Unlearn Epoch 18; lr=0.02 selected Epoch 147 in an 800-epoch run.
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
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


OPT_TUNE_PYTHON="python"

"$OPT_TUNE_PYTHON" -u main_mixer_continual_learn.py \
    --lr 0.02 \
    --seed 10 \
    --gpu_id "${GPU_ID:-0}" \
    --unlearn_class 2 \
    --epochs 800 \
    --lora_rank 8 \
    --lora_layers last_block \
    --continual_lora_rank 8 \
    --continual_lora_layers all \
    --unlearn_checkpoint $ROOT/Fig_version_1/run_unlearn/model.pth \
    --model_name continual_epoch18_lr0.02 \
    --save_path $ROOT/Fig_version_1/run_continual/model.pth \
    --tsne_save_dir $ROOT/Fig_version_1/run_continual \
    --selection_metric min_retain \
    --max_forget_acc 0.0 \
    --loss_mode worst_class \
    --worst_class_weight 1.0 \
    --new_class 5 \
    --distill_weight 0.0 \
    --new_class_compactness_weight 0.1 \
    --logit_compactness_weight 0.0 \
    --new_class_weight 1.0 \
    --train_adapters continual \
    "$@" 2>&1 | tee "$LOG_DIR/run_continual.log"
