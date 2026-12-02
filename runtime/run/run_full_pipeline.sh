#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${RUN_DIR}/common.sh"

for name in DATA_ROOT TRAIN_ANN_PKL VAL_ANN_PKL BBOX_CKPT KEYPOINT_CKPT AE_CKPT PERCEPTION_CKPT; do
  require_var "${name}"
done

bash "${RUN_DIR}/00_check_bundle.sh"

for split in train val; do
  if [[ "${split}" == "train" ]]; then
    ann="${TRAIN_ANN_PKL}"
  else
    ann="${VAL_ANN_PKL}"
  fi
  SPLIT="${split}" ANN_PKL="${ann}" \
    AUX_ROOT="${WORK_ROOT}/perception/${split}/aux_cache" \
    bash "${RUN_DIR}/03_build_occlusion_aux_cache.sh"
  SPLIT="${split}" ANN_PKL="${ann}" \
    AUX_ROOT="${WORK_ROOT}/perception/${split}/aux_cache" \
    PERCEPTION_OUTPUT="${WORK_ROOT}/perception/${split}/formatted" \
    bash "${RUN_DIR}/04_run_perception.sh"
done

PERCEPTION_TRAIN_RESULT="${WORK_ROOT}/perception/train/formatted/pts_bbox/results_nusc.json" \
PERCEPTION_VAL_RESULT="${WORK_ROOT}/perception/val/formatted/pts_bbox/results_nusc.json" \
  bash "${RUN_DIR}/05_run_planning_adapter.sh"
