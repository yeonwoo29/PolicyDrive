#!/usr/bin/env bash
set -euo pipefail

cd /workspace/clip

EXP_NAME="${EXP_NAME:-multilabel_clip_nuscenes_resume_epoch021_fast_20260514}"
LABELS_JSONL="${LABELS_JSONL:-/workspace/clip/outputs/nuscenes_clip_keypoint_visibility_full.jsonl}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-/workspace/clip/runs/checkpoints/multilabel_clip_nuscenes_resume_from_kitti_20260513_epochs/epoch_021.pt}"

LOG_PATH="/workspace/clip/runs/checkpoints/${EXP_NAME}.log"
PID_PATH="/workspace/clip/runs/checkpoints/${EXP_NAME}.pid"
CHECKPOINT_PATH="/workspace/clip/runs/checkpoints/${EXP_NAME}_best.pt"
EPOCH_DIR="/workspace/clip/runs/checkpoints/${EXP_NAME}_epochs"
METRICS_JSON="/workspace/clip/outputs/metrics_${EXP_NAME}.json"
METRICS_MD="/workspace/clip/outputs/metrics_${EXP_NAME}.md"

mkdir -p /workspace/clip/runs/checkpoints "$EPOCH_DIR" /workspace/clip/outputs
echo "$$" > "$PID_PATH"

exec > >(tee -a "$LOG_PATH") 2>&1

echo "[run] exp_name=${EXP_NAME}"
echo "[run] labels=${LABELS_JSONL}"
echo "[run] resume_checkpoint=${RESUME_CHECKPOINT}"
echo "[run] checkpoint_path=${CHECKPOINT_PATH}"
echo "[run] epoch_dir=${EPOCH_DIR}"
echo "[run] metrics_json=${METRICS_JSON}"
echo "[run] batch_size=64"
echo "[run] num_workers=4"
echo "[run] start_time=$(date -Is)"

python3 -u scripts/train_clip_multilabel.py \
  --labels-jsonl "$LABELS_JSONL" \
  --prompt-file /workspace/clip/scripts/clip_occlusion_prompts_13.txt \
  --model-name-or-path openai/clip-vit-base-patch32 \
  --train-mode vision_only \
  --epochs 50 \
  --batch-size 64 \
  --lr-model 5e-6 \
  --lr-head 2.5e-4 \
  --weight-decay 1e-4 \
  --num-workers 4 \
  --seed 13 \
  --device cuda \
  --no-occlusion-policy exclusive \
  --resume-checkpoint "$RESUME_CHECKPOINT" \
  --checkpoint-path "$CHECKPOINT_PATH" \
  --save-every-epoch-dir "$EPOCH_DIR" \
  --metrics-json "$METRICS_JSON" \
  --metrics-md "$METRICS_MD" \
  --log-every 200 \
  --early-stopping-patience 5 \
  --early-stopping-min-delta 0.001

echo "[run] end_time=$(date -Is)"
