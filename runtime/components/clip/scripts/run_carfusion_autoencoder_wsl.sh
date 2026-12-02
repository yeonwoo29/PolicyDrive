#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/workspace/clip"
KEYPOINT_REPO="/workspace/keypoint"
CARFUSION_ROOT="/data/cropped_carfusion"
CHECKPOINT="/workspace/keypoint/outputs/carfusion_kpbox_margin_crop_hp_l10_r10_t10_b20/model_best.pth"
DATASET_OUT="/workspace/clip/outputs/carfusion_2ddet_autoencoder_dataset"
AE_CKPT="/workspace/clip/runs/checkpoints/carfusion_2ddet_autoencoder.pt"
AE_METRICS="/workspace/clip/outputs/carfusion_2ddet_autoencoder_metrics.json"
LOG_PATH="/workspace/clip/outputs/carfusion_2ddet_autoencoder_live.log"

LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:--1}"
EPOCHS="${EPOCHS:-120}"
BATCH_SIZE="${BATCH_SIZE:-256}"

mkdir -p "$(dirname "${LOG_PATH}")"
cd "${REPO_ROOT}"

{
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] build_carfusion_2ddet_autoencoder_dataset"
  python3 -u scripts/build_carfusion_2ddet_autoencoder_dataset.py \
    --carfusion-root "${CARFUSION_ROOT}" \
    --keypoint-repo "${KEYPOINT_REPO}" \
    --checkpoint "${CHECKPOINT}" \
    --output-dir "${DATASET_OUT}" \
    --dataset carfusion_kpbox_crop_hp \
    --gpus 0 \
    --limit-per-split "${LIMIT_PER_SPLIT}" \
    --progress-every 500

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] train_vehicle_keypoint_autoencoder"
  python3 -u scripts/train_vehicle_keypoint_autoencoder.py train \
    --jsonl "${DATASET_OUT}/pairs.jsonl" \
    --pred-field pred_keypoints \
    --gt-field gt_keypoints \
    --split-field split \
    --train-split-values train \
    --val-split-values val \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --device cuda \
    --checkpoint "${AE_CKPT}" \
    --metrics-json "${AE_METRICS}"
} 2>&1 | tee "${LOG_PATH}"
