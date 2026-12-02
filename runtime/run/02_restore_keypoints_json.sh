#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_var RECON_INPUT_JSON
require_var AE_CKPT
require_file "${RECON_INPUT_JSON}"
require_file "${AE_CKPT}"

RECON_OUTPUT_JSON="${RECON_OUTPUT_JSON:-${WORK_ROOT}/keypoint_reconstruction/restored.jsonl}"
mkdir -p "$(dirname "${RECON_OUTPUT_JSON}")"

conda_run "${OCCLUSION_ENV:-perception}" \
  python "${AE_SCRIPT_ROOT}/train_clip_gated_vehicle_keypoint_autoencoder.py" restore \
  --checkpoint "${AE_CKPT}" \
  --input-json "${RECON_INPUT_JSON}" \
  --input-field "${RECON_INPUT_FIELD:-pred_keypoints}" \
  --clip-field "${RECON_CLIP_FIELD:-clip_cosine_similarity}" \
  --output-json "${RECON_OUTPUT_JSON}" \
  --output-field restored_keypoints \
  --gate-field restoration_gate

echo "[ok] Restored keypoints: ${RECON_OUTPUT_JSON}"

