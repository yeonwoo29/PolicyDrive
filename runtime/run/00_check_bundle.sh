#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

required_sources=(
  "${KEYPOINT_ROOT}/two_stage_keypoint.py"
  "${CLIP_ROOT}/clip/clip.py"
  "${AE_SCRIPT_ROOT}/pipeline_core.py"
  "${AE_SCRIPT_ROOT}/train_clip_gated_vehicle_keypoint_autoencoder.py"
  "${PERCEPTION_ROOT}/tools/build_2ddet_clip_kp_aux_cache.py"
  "${PERCEPTION_ROOT}/mmdet3d/models/necks/keypoint_cross_attention.py"
  "${PERCEPTION_ROOT}/mmdet3d/models/necks/rcsample_kp_aux.py"
  "${PLANNING_ROOT}/projects/mmdet3d_plugin/models/external_det_adapter.py"
)

for path in "${required_sources[@]}"; do
  require_file "${path}"
done

command -v conda >/dev/null
command -v python >/dev/null

echo "[ok] Bundle source files are present."
echo "[ok] BUNDLE_ROOT=${BUNDLE_ROOT}"
echo "[ok] WORK_ROOT=${WORK_ROOT}"
echo "[info] External checkpoints and nuScenes paths are checked by each stage."
