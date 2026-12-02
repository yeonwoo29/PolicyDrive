#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_var RECON_TRAIN_JSONL
require_file "${RECON_TRAIN_JSONL}"

RECON_CKPT_OUT="${RECON_CKPT_OUT:-${WORK_ROOT}/checkpoints/keypoint_reconstruction.pt}"
RECON_METRICS_OUT="${RECON_METRICS_OUT:-${WORK_ROOT}/metrics/keypoint_reconstruction.json}"
mkdir -p "$(dirname "${RECON_CKPT_OUT}")" "$(dirname "${RECON_METRICS_OUT}")"

conda_run "${OCCLUSION_ENV:-perception}" \
  python "${AE_SCRIPT_ROOT}/train_clip_gated_vehicle_keypoint_autoencoder.py" train \
  --jsonl "${RECON_TRAIN_JSONL}" \
  --pred-field "${RECON_PRED_FIELD:-pred_keypoints}" \
  --gt-field "${RECON_GT_FIELD:-gt_keypoints}" \
  --clip-field "${RECON_CLIP_FIELD:-clip_cosine_similarity}" \
  --occlusion-target-field "${RECON_OCC_FIELD:-occlusion_target}" \
  --epochs "${RECON_EPOCHS:-120}" \
  --batch-size "${RECON_BATCH_SIZE:-256}" \
  --checkpoint "${RECON_CKPT_OUT}" \
  --metrics-json "${RECON_METRICS_OUT}"

echo "[ok] Reconstruction checkpoint: ${RECON_CKPT_OUT}"

