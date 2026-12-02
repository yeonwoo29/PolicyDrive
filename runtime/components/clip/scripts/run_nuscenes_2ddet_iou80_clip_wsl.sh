#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/clip"
cd "$ROOT"

LOG_DIR="$ROOT/runs/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/nuscenes_2ddet_iou80_clip_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG") 2>&1

echo "[env] started_at=$(date -Is)"
echo "[env] cwd=$(pwd)"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "[env] HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "[env] TRANSFORMERS_OFFLINE=$TRANSFORMERS_OFFLINE"

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate 2ddet
  echo "[env] conda_env=${CONDA_DEFAULT_ENV:-unknown}"
else
  echo "[env] conda_not_found=true"
fi

echo "[env] python=$(command -v python3)"
python3 - <<'PY'
import os
import sys

print(f"[env] python_executable={sys.executable}")
print(f"[env] sys_prefix={sys.prefix}")
print(f"[env] virtual_env={os.environ.get('VIRTUAL_ENV')}")
try:
    import torch

    print(f"[env] torch={torch.__version__}")
    print(f"[env] cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[env] gpu={torch.cuda.get_device_name(0)}")
except Exception as exc:
    print(f"[env] torch_error={exc!r}")
PY

PRED_JSONL="/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_predictions.jsonl"
MANIFEST="/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl"
NUSC_ROOT="/data/nuscene"

LABEL_JSONL="$ROOT/outputs/nuscenes_2ddet_iou80_kitti_template_labels.jsonl"
SUMMARY_JSON="$ROOT/outputs/nuscenes_2ddet_iou80_kitti_template_labels.summary.json"
CROP_DIR="$ROOT/outputs/nuscenes_2ddet_iou80_kitti_template_crops"
VIZ_DIR="$ROOT/visualizations/nuscenes_2ddet_iou80_kitti_template_labels_100"

RESUME_CKPT="$ROOT/runs/checkpoints/best.pt"
OUT_CKPT="$ROOT/runs/checkpoints/multilabel_clip_nuscenes_2ddet_iou80_kitti_template.pt"
EPOCH_DIR="$ROOT/runs/checkpoints/multilabel_clip_nuscenes_2ddet_iou80_kitti_template_epochs"
METRICS_JSON="$ROOT/outputs/metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.json"
METRICS_MD="$ROOT/outputs/metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.md"

echo "[stage] build labels from 2ddet detections matched to GT IoU>=0.8"
python3 scripts/build_nuscenes_clip_labels_from_2ddet_bboxes.py \
  --predictions-jsonl "$PRED_JSONL" \
  --manifest "$MANIFEST" \
  --nuscenes-root "$NUSC_ROOT" \
  --version v1.0-trainval \
  --category car \
  --iou-threshold 0.8 \
  --crop-dir "$CROP_DIR" \
  --output-jsonl "$LABEL_JSONL" \
  --output-summary "$SUMMARY_JSON" \
  --viz-dir "$VIZ_DIR" \
  --viz-count 100 \
  --annotation-cache-db "$ROOT/outputs/cache/nuscenes_sample_annotation.sqlite3" \
  --progress-every 1000 \
  --resume

echo "[stage] train CLIP occlusion model from KITTI checkpoint"
python3 scripts/train_clip_multilabel.py \
  --labels-jsonl "$LABEL_JSONL" \
  --prompt-file "$ROOT/scripts/clip_occlusion_prompts_13.txt" \
  --model-name-or-path openai/clip-vit-base-patch32 \
  --train-mode vision_only \
  --epochs 80 \
  --batch-size 64 \
  --num-workers 4 \
  --lr-model 5e-6 \
  --lr-head 2.5e-4 \
  --weight-decay 1e-4 \
  --resume-checkpoint "$RESUME_CKPT" \
  --checkpoint-path "$OUT_CKPT" \
  --save-every-epoch-dir "$EPOCH_DIR" \
  --metrics-json "$METRICS_JSON" \
  --metrics-md "$METRICS_MD" \
  --no-occlusion-policy exclusive \
  --early-stopping-patience 10 \
  --early-stopping-min-delta 1e-4 \
  --log-every 200

echo "[done] finished_at=$(date -Is)"
echo "[done] log=$LOG"
echo "[done] labels=$LABEL_JSONL"
echo "[done] crops=$CROP_DIR"
echo "[done] viz=$VIZ_DIR"
echo "[done] checkpoint=$OUT_CKPT"
