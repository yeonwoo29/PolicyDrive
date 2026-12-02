#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/workspace/keypoint"
LOG_PATH="/workspace/keypoint/outputs/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20_live_console.txt"

cd "${REPO_ROOT}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting WSL margin-crop keypoint training" > "${LOG_PATH}"

exec python3 -u train_carfusion_kpbox_margin_crop_hp.py \
  --raw-root /data/carfusion \
  --stage1-ann-dir /workspace/keypoint/annotations/carfusion_kpbox \
  --margin-ann-dir /workspace/keypoint/annotations/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20 \
  --crop-image-root /data/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20/images \
  --pretrain /workspace/keypoint/weights/model_best.pth \
  --save-dir /workspace/keypoint/outputs/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20 \
  --viz-root /workspace/keypoint/outputs/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20_viz \
  --num-epochs 25 \
  --batch-size 4 \
  --num-workers 2 \
  --gpus 0 \
  --use-tqdm \
  >> "${LOG_PATH}" 2>&1
