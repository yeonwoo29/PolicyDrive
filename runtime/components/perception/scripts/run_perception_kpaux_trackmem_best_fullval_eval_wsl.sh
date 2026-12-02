#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

JSONL=/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
VAL_PKL=/data/nuscene/perception-nuscenes_infos_val.pkl
CONFIG=configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py
CKPT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/shard_095/epoch_1_ema.pth
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010
AUX_ROOT="${WORK_DIR}/aux_cache"
FORMATTED_DIR="${WORK_DIR}/eval/formatted"
EVAL_DIR="${WORK_DIR}/eval/full_val"

test -f "${JSONL}"
test -f "${VAL_PKL}"
test -f "${CKPT}"

mkdir -p "${WORK_DIR}" "${FORMATTED_DIR}" "${EVAL_DIR}"

if [ ! -f "${AUX_ROOT}/summary.json" ]; then
  python tools/build_kp_aux_cache_tracking_memory_from_bbox_keypoint_jsonl.py \
    --jsonl "${JSONL}" \
    --output-root "${AUX_ROOT}" \
    --infos-pkl "${VAL_PKL}" \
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
fi

python tools/test.py \
  "${CONFIG}" \
  "${CKPT}" \
  --format-only \
  --eval-options "jsonfile_prefix=${FORMATTED_DIR}" \
  --cfg-options \
  "data.test.ann_file=${VAL_PKL}" \
  "data.val.ann_file=${VAL_PKL}" \
  "aux_cache_root=${AUX_ROOT}" \
  "data.test.pipeline.0.aux_cache_root=${AUX_ROOT}" \
  "data.val.pipeline.0.aux_cache_root=${AUX_ROOT}" \
  "data.test.pipeline.0.aux_score_thresh=0.10" \
  "data.val.pipeline.0.aux_score_thresh=0.10"

python tools/eval_nuscenes_subset.py \
  --result-path "${FORMATTED_DIR}/pts_bbox/results_nusc.json" \
  --output-dir "${EVAL_DIR}"
