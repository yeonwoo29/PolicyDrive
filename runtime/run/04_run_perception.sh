#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_var ANN_PKL
require_var PERCEPTION_CKPT
require_file "${ANN_PKL}"
require_file "${PERCEPTION_CKPT}"

SPLIT="${SPLIT:-val}"
AUX_ROOT="${AUX_ROOT:-${WORK_ROOT}/perception/${SPLIT}/aux_cache}"
PERCEPTION_OUTPUT="${PERCEPTION_OUTPUT:-${WORK_ROOT}/perception/${SPLIT}/formatted}"
PERCEPTION_CONFIG="${PERCEPTION_CONFIG:-configs/perception/perception-r50-nuimage-cbgs-kpaux.py}"
mkdir -p "${PERCEPTION_OUTPUT}"

cd "${PERCEPTION_ROOT}"
conda_run "${PERCEPTION_ENV:-perception}" \
  python tools/test.py \
  "${PERCEPTION_CONFIG}" \
  "${PERCEPTION_CKPT}" \
  --format-only \
  --eval-options "jsonfile_prefix=${PERCEPTION_OUTPUT}" \
  --cfg-options \
  "data.test.ann_file=${ANN_PKL}" \
  "data.val.ann_file=${ANN_PKL}" \
  "aux_cache_root=${AUX_ROOT}" \
  "data.test.pipeline.0.aux_cache_root=${AUX_ROOT}" \
  "data.val.pipeline.0.aux_cache_root=${AUX_ROOT}" \
  "data.test.pipeline.0.aux_score_thresh=${AUX_SCORE_THRESH:-0.10}" \
  "data.val.pipeline.0.aux_score_thresh=${AUX_SCORE_THRESH:-0.10}"

RESULT_JSON="${PERCEPTION_OUTPUT}/pts_bbox/results_nusc.json"
require_file "${RESULT_JSON}"
echo "[ok] Perception perception result: ${RESULT_JSON}"

