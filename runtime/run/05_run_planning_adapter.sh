#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_var PERCEPTION_TRAIN_RESULT
require_var PERCEPTION_VAL_RESULT
require_file "${PERCEPTION_TRAIN_RESULT}"
require_file "${PERCEPTION_VAL_RESULT}"

export PERCEPTION_TRAIN_RESULT
export PERCEPTION_VAL_RESULT
export PLANNING_WORK_DIR="${PLANNING_WORK_DIR:-${WORK_ROOT}/planning_perception_adapter}"
export PLANNING_CKPT="${PLANNING_CKPT:-}"

cd "${PLANNING_ROOT}"
export PYTHONPATH="${PLANNING_ROOT}:${PYTHONPATH:-}"
conda_run "${PLANNING_ENV:-dd_mamba}" \
  python tools/train.py \
  projects/configs/planning_configs/planning_perception_adapter_portable.py \
  --gpus 1 \
  --deterministic

echo "[ok] Planning output: ${PLANNING_WORK_DIR}"

