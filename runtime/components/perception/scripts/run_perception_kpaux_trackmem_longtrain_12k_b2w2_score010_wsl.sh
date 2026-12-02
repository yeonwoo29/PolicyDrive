#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

CONFIG=configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-longtrain-b2w2.py
START_CKPT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/shard_095/epoch_1_ema.pth
SRC_WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-longtrain-12k-b2-score010
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-longtrain-12k-b2w2-score010
MANIFEST="${SRC_WORK_DIR}/shards/manifest.json"
AUX_ROOT="${SRC_WORK_DIR}/aux_cache"
FULL_AUX_ROOT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/aux_cache
FULL_VAL_PKL=/data/nuscene/perception-nuscenes_infos_val.pkl
MAX_SHARDS="${MAX_SHARDS:-6}"

test -f "${CONFIG}"
test -f "${START_CKPT}"
test -f "${MANIFEST}"
test -f "${AUX_ROOT}/summary.json"
test -f "${FULL_AUX_ROOT}/summary.json"
test -f "${FULL_VAL_PKL}"

mkdir -p "${WORK_DIR}"

python tools/run_kpaux_jsonl_fast100.py \
  --config "${CONFIG}" \
  --work-dir "${WORK_DIR}" \
  --manifest "${MANIFEST}" \
  --initial-checkpoint "${START_CKPT}" \
  --max-shards "${MAX_SHARDS}" \
  --aux-score-thresh 0.10 \
  --aux-cache-root "${AUX_ROOT}"

FINAL_SHARD="$(printf 'shard_%03d' "$((MAX_SHARDS - 1))")"
FINAL_CKPT="${WORK_DIR}/${FINAL_SHARD}/epoch_1_ema.pth"
if [ ! -f "${FINAL_CKPT}" ]; then
  FINAL_CKPT="${WORK_DIR}/${FINAL_SHARD}/epoch_1.pth"
fi
test -f "${FINAL_CKPT}"

FORMATTED_DIR="${WORK_DIR}/eval_full/formatted"
EVAL_DIR="${WORK_DIR}/eval_full/full_val"
mkdir -p "${FORMATTED_DIR}" "${EVAL_DIR}"

python tools/test.py \
  "${CONFIG}" \
  "${FINAL_CKPT}" \
  --format-only \
  --eval-options "jsonfile_prefix=${FORMATTED_DIR}" \
  --cfg-options \
  "data.test.ann_file=${FULL_VAL_PKL}" \
  "data.val.ann_file=${FULL_VAL_PKL}" \
  "aux_cache_root=${FULL_AUX_ROOT}" \
  "data.test.pipeline.0.aux_cache_root=${FULL_AUX_ROOT}" \
  "data.val.pipeline.0.aux_cache_root=${FULL_AUX_ROOT}" \
  "data.test.pipeline.0.aux_score_thresh=0.10" \
  "data.val.pipeline.0.aux_score_thresh=0.10"

python tools/eval_nuscenes_subset.py \
  --result-path "${FORMATTED_DIR}/pts_bbox/results_nusc.json" \
  --output-dir "${EVAL_DIR}"

python -c "import json; p='${EVAL_DIR}/metrics_summary.json'; s=json.load(open(p)); print(json.dumps({'full_val': p, 'mAP': s['mean_ap'], 'NDS': s['nd_score'], 'mATE': s['tp_errors']['trans_err'], 'mASE': s['tp_errors']['scale_err'], 'mAOE': s['tp_errors']['orient_err'], 'mAVE': s['tp_errors']['vel_err'], 'mAAE': s['tp_errors']['attr_err']}, indent=2))"
