#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
stage="${1:?Usage: train_figure5.sh {backbone|learn|unlearn|continual_learn|unlearn_full|continual_full} [training options]}"
shift
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
data="${UNLEARNCANVAS_ROOT:-dataset/canvas10}"
base="${DIT_BACKBONE:-weights/dit_backbone.pt}"
unlearn="${UNLEARN_ADAPTER:-weights/unlearn_adapter.pt}"
common=(--data-path "$data" --model DiT-B/2 --convnext --num-classes 30
        --image-size 128 --subfolders Cats Dogs Rabbits
        --global-batch-size 16 --global-seed 0 --lr 0.0002)
ul=(--ul --ckpt-path "$base" --data-path-gen "$data" --ul-num-classes-begin-gen 0
    --ul-num-classes-gen 12 --ul-classes 0 1 2 3 4 5)
cl=(--cl --old-num-classes-begin 6 --old-num-classes 6
    --cl-num-classes-begin 12 --cl-num-classes 6 --k-gr 3)

case "$stage" in
    backbone)
        args=(--cl-num-classes-begin 0 --cl-num-classes 12 --num-workers 16
              --epochs 20000 --max-steps 230000 --ckpt-every 10000) ;;
    learn)
        exec python train_task1_rram_lora.py --data-path "$data" --ckpt-path "$base" \
             --results-dir outputs/training/learn --noise-std 0.5 --noise-seed 10 \
             --seed 0 --eval-seed 123 --steps 1000 "$@" ;;
    unlearn)
        args=("${ul[@]}" --lora --lora-r 4 --num-workers 64
              --epochs 20000 --max-steps 300000 --ckpt-every 5000) ;;
    continual_learn)
        args=("${cl[@]}" --ckpt-path "$base" --ckpt-lora-path "$unlearn"
              --lora --lora-r 4 --multi-lora --num-workers 16
              --epochs 50000 --max-steps 1100000 --ckpt-every 100000) ;;
    unlearn_full)
        args=("${ul[@]}" --num-workers 64 --epochs 20000
              --max-steps 50000 --ckpt-every 5000) ;;
    continual_full)
        args=("${cl[@]}" --ckpt-path "${UNLEARN_FULL_BACKBONE:?Set UNLEARN_FULL_BACKBONE to the Unlearn full-parameter step-50000 checkpoint}"
              --num-workers 16 --epochs 50000 --max-steps 100000 --ckpt-every 100000) ;;
    *) echo "Unknown training stage: $stage" >&2; exit 2 ;;
esac

exec torchrun --standalone --nproc-per-node=1 train_cl.py "${common[@]}" \
     --results-dir "outputs/training/$stage" "${args[@]}" "$@"
