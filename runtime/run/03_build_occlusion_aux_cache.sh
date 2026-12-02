#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_var DATA_ROOT
require_var ANN_PKL
require_var BBOX_CKPT
require_var KEYPOINT_CKPT
require_var AE_CKPT
require_file "${ANN_PKL}"
require_file "${BBOX_CKPT}"
require_file "${KEYPOINT_CKPT}"
require_file "${AE_CKPT}"
require_file "${PROMPT_FILE}"

SPLIT="${SPLIT:-val}"
AUX_ROOT="${AUX_ROOT:-${WORK_ROOT}/perception/${SPLIT}/aux_cache}"
mkdir -p "${AUX_ROOT}"

cd "${PERCEPTION_ROOT}"
conda_run "${OCCLUSION_ENV:-perception}" \
  python tools/build_2ddet_clip_kp_aux_cache.py \
  --ann-pkl "${ANN_PKL}" \
  --data-root "${DATA_ROOT}" \
  --output-root "${AUX_ROOT}" \
  --keypoint-repo "${KEYPOINT_ROOT}" \
  --clip-repo "${CLIP_ROOT}" \
  --autoencoder-script-dir "${AE_SCRIPT_ROOT}" \
  --prompt-file "${PROMPT_FILE}" \
  --bbox-checkpoint "${BBOX_CKPT}" \
  --keypoint-checkpoint "${KEYPOINT_CKPT}" \
  --autoencoder-checkpoint "${AE_CKPT}" \
  --clip-model "${CLIP_MODEL:-ViT-B/32}" \
  --max-detections "${MAX_DETECTIONS:-20}" \
  --stage1-score-thresh "${STAGE1_SCORE_THRESH:-0.15}" \
  --stage2-score-thresh "${STAGE2_SCORE_THRESH:-0.10}" \
  --skip-existing

echo "[ok] CLIP occlusion + reconstructed-keypoint cache: ${AUX_ROOT}"

