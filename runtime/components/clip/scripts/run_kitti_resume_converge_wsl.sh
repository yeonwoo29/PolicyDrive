#!/usr/bin/env bash
set -euo pipefail

cd /workspace/clip

LOG_PATH="runs/checkpoints/multilabel_clip_kitti_resume_converged.log"
mkdir -p runs/checkpoints outputs

exec > >(tee -a "${LOG_PATH}") 2>&1

echo "[run] started_at=$(date --iso-8601=seconds)"
echo "[run] cwd=$(pwd)"
echo "[run] log=${LOG_PATH}"
echo "[run] resume_checkpoint=runs/checkpoints/multilabel_clip_kitti_resume_best.pt"

python3 -u scripts/train_clip_multilabel.py \
  --labels-jsonl /workspace/clip/outputs/kitti_clip_keypoint_visibility_full.jsonl \
  --prompt-file /workspace/clip/scripts/clip_occlusion_prompts_13.txt \
  --model-name-or-path openai/clip-vit-base-patch32 \
  --train-mode vision_only \
  --epochs 50 \
  --batch-size 32 \
  --lr-model 1e-5 \
  --lr-head 5e-4 \
  --weight-decay 1e-4 \
  --num-workers 0 \
  --seed 13 \
  --device cuda \
  --no-occlusion-policy exclusive \
  --resume-checkpoint /workspace/clip/runs/checkpoints/multilabel_clip_kitti_resume_best.pt \
  --checkpoint-path /workspace/clip/runs/checkpoints/multilabel_clip_kitti_resume_converged_best.pt \
  --save-every-epoch-dir /workspace/clip/runs/checkpoints/multilabel_clip_kitti_resume_converged_epochs \
  --metrics-json /workspace/clip/outputs/metrics_train_clip_multilabel_kitti_resume_converged.json \
  --metrics-md /workspace/clip/outputs/metrics_train_clip_multilabel_kitti_resume_converged.md \
  --log-every 50 \
  --early-stopping-patience 5 \
  --early-stopping-min-delta 0.001

echo "[run] finished_at=$(date --iso-8601=seconds)"
