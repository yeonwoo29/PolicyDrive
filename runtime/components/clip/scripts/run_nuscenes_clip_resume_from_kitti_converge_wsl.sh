#!/usr/bin/env bash
set -euo pipefail

cd /workspace/clip

EXP_NAME="${EXP_NAME:-multilabel_clip_nuscenes_resume_from_kitti_20260513}"
LOG_PATH="runs/checkpoints/${EXP_NAME}.log"
PID_PATH="runs/checkpoints/${EXP_NAME}.pid"
CHECKPOINT_PATH="runs/checkpoints/${EXP_NAME}_best.pt"
EPOCH_DIR="runs/checkpoints/${EXP_NAME}_epochs"
METRICS_JSON="outputs/metrics_${EXP_NAME}.json"
METRICS_MD="outputs/metrics_${EXP_NAME}.md"

mkdir -p runs/checkpoints outputs "${EPOCH_DIR}"
echo "$$" > "${PID_PATH}"

exec > >(tee -a "${LOG_PATH}") 2>&1

echo "[run] started_at=$(date --iso-8601=seconds)"
echo "[run] cwd=$(pwd)"
echo "[run] exp_name=${EXP_NAME}"
echo "[run] log=${LOG_PATH}"
echo "[run] pid_path=${PID_PATH}"
echo "[run] labels=/workspace/clip/outputs/nuscenes_clip_keypoint_visibility_full.jsonl"
echo "[run] resume_checkpoint=/workspace/clip/runs/checkpoints/best.pt"
echo "[run] checkpoint_path=/workspace/clip/${CHECKPOINT_PATH}"

python3 -u scripts/train_clip_multilabel.py \
  --labels-jsonl /workspace/clip/outputs/nuscenes_clip_keypoint_visibility_full.jsonl \
  --prompt-file /workspace/clip/scripts/clip_occlusion_prompts_13.txt \
  --model-name-or-path openai/clip-vit-base-patch32 \
  --train-mode vision_only \
  --epochs 50 \
  --batch-size 32 \
  --lr-model 5e-6 \
  --lr-head 2.5e-4 \
  --weight-decay 1e-4 \
  --num-workers 0 \
  --seed 13 \
  --device cuda \
  --no-occlusion-policy exclusive \
  --resume-checkpoint /workspace/clip/runs/checkpoints/best.pt \
  --checkpoint-path "/workspace/clip/${CHECKPOINT_PATH}" \
  --save-every-epoch-dir "/workspace/clip/${EPOCH_DIR}" \
  --metrics-json "/workspace/clip/${METRICS_JSON}" \
  --metrics-md "/workspace/clip/${METRICS_MD}" \
  --log-every 200 \
  --early-stopping-patience 5 \
  --early-stopping-min-delta 0.001

echo "[run] finished_at=$(date --iso-8601=seconds)"
