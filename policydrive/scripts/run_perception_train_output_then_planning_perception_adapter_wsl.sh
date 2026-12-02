#!/usr/bin/env bash
set -euo pipefail

CONDA_SH="${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
GEO_REPO=/workspace/multiview/Perception
DD_REPO=/workspace/policydrive/Planning-Nusc_command_free_v3

JSONL=/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
TRAIN_PKL=/data/nuscene/perception-nuscenes_infos_train.pkl
VAL_PKL=/data/nuscene/perception-nuscenes_infos_val.pkl
GEO_CONFIG=configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py
GEO_CKPT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/shard_095/epoch_1_ema.pth
GEO_WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-best-train-score010
GEO_AUX_ROOT="${GEO_WORK_DIR}/aux_cache"
GEO_FORMATTED_DIR="${GEO_WORK_DIR}/eval/formatted"
GEO_RESULT_JSON="${GEO_FORMATTED_DIR}/pts_bbox/results_nusc.json"

DD_CONFIG=projects/configs/planning_configs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2_perception_adapter_train.py

source "${CONDA_SH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

test -f "${JSONL}"
test -f "${TRAIN_PKL}"
test -f "${VAL_PKL}"
test -f "${GEO_CKPT}"

mkdir -p "${GEO_WORK_DIR}" "${GEO_FORMATTED_DIR}"

cd "${GEO_REPO}"
conda activate perception
python - <<'PY'
import os
import torch
print(
    "[gpu] Perception env:",
    "CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"),
    "torch_cuda=", torch.cuda.is_available(),
    "device=", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    flush=True,
)
PY

if [ ! -f "${GEO_AUX_ROOT}/summary.json" ]; then
  echo "[1/3] Building Perception train aux cache: ${GEO_AUX_ROOT}"
  python tools/build_kp_aux_cache_tracking_memory_from_bbox_keypoint_jsonl.py \
    --jsonl "${JSONL}" \
    --output-root "${GEO_AUX_ROOT}" \
    --infos-pkl "${TRAIN_PKL}" \
    --min-bbox-score 0.10 \
    --min-keypoint-score 0.0 \
    --topk 20 \
    --score-mode bbox \
    --new-object-score 0.20 \
    --false-score-floor 0.101 \
    --false-score-scale 0.35 \
    --memory-match-iou 0.10 \
    --memory-match-center-ratio 0.35 \
    --memory-max-age-sec 1.5 \
    --empty-for-missing
else
  echo "[1/3] Perception train aux cache already exists: ${GEO_AUX_ROOT}/summary.json"
fi

if [ ! -f "${GEO_RESULT_JSON}" ]; then
  echo "[2/3] Running Perception train split format-only inference"
  python tools/test.py \
    "${GEO_CONFIG}" \
    "${GEO_CKPT}" \
    --format-only \
    --eval-options "jsonfile_prefix=${GEO_FORMATTED_DIR}" \
    --cfg-options \
    "data.test.ann_file=${TRAIN_PKL}" \
    "data.val.ann_file=${TRAIN_PKL}" \
    "aux_cache_root=${GEO_AUX_ROOT}" \
    "data.test.pipeline.0.aux_cache_root=${GEO_AUX_ROOT}" \
    "data.val.pipeline.0.aux_cache_root=${GEO_AUX_ROOT}" \
    "data.test.pipeline.0.aux_score_thresh=0.10" \
    "data.val.pipeline.0.aux_score_thresh=0.10"
else
  echo "[2/3] Perception train result already exists: ${GEO_RESULT_JSON}"
fi

test -s "${GEO_RESULT_JSON}"

python - <<PY
import json
p = "${GEO_RESULT_JSON}"
d = json.load(open(p, "r"))
print("[2/3] Perception train result tokens:", len(d.get("results", {})))
print("[2/3] Perception train result path:", p)
PY

echo "[3/3] Starting Planning Perception-adapter stage2 fine-tuning"
conda activate "${PLANNING_ENV:-dd_mamba}"
cd "${DD_REPO}"
python - <<'PY'
import os
import torch
print(
    "[gpu] Planning env:",
    "CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"),
    "torch_cuda=", torch.cuda.is_available(),
    "device=", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    flush=True,
)
PY
export PYTHONPATH="${DD_REPO}:${PYTHONPATH:-}"
python - <<'PY'
import projects
print("[env] Planning projects import ok:", list(projects.__path__)[:1])
PY
python tools/train.py "${DD_CONFIG}" --gpus 1 --deterministic
