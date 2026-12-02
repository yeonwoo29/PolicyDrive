#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

JSONL=/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
TRAIN_PKL=/data/nuscene/perception-nuscenes_infos_train.pkl
FULL_VAL_PKL=/data/nuscene/perception-nuscenes_infos_val.pkl
CONFIG=configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-longtrain-b2.py
START_CKPT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500/shard_095/epoch_1_ema.pth
FULL_AUX_ROOT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/aux_cache

WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-longtrain-12k-b2-score010
SHARD_DIR="${WORK_DIR}/shards"
AUX_ROOT="${WORK_DIR}/aux_cache"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-12000}"
NUM_SHARDS="${NUM_SHARDS:-6}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-500}"

test -f "${JSONL}"
test -f "${TRAIN_PKL}"
test -f "${FULL_VAL_PKL}"
test -f "${CONFIG}"
test -f "${START_CKPT}"
test -f "${FULL_AUX_ROOT}/summary.json"

mkdir -p "${WORK_DIR}" "${SHARD_DIR}"

if [ ! -f "${SHARD_DIR}/manifest.json" ]; then
  python tools/make_nuscenes_fast100_shards.py \
    --train-pkl "${TRAIN_PKL}" \
    --val-pkl "${FULL_VAL_PKL}" \
    --output-dir "${SHARD_DIR}" \
    --num-shards "${NUM_SHARDS}" \
    --train-max-samples "${TRAIN_MAX_SAMPLES}" \
    --val-max-samples "${VAL_MAX_SAMPLES}"
fi

VAL_SUBSET_PKL="$(SHARD_DIR="${SHARD_DIR}" python -c 'import json, os; print(json.load(open(os.path.join(os.environ["SHARD_DIR"], "manifest.json")))["val_subset_pkl"])')"

if [ ! -f "${AUX_ROOT}/summary.json" ]; then
  python tools/build_kp_aux_cache_tracking_memory_from_bbox_keypoint_jsonl.py \
    --jsonl "${JSONL}" \
    --output-root "${AUX_ROOT}" \
    --infos-pkl "${SHARD_DIR}"/train_shards/*.pkl "${VAL_SUBSET_PKL}" \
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

python tools/run_kpaux_jsonl_fast100.py \
  --config "${CONFIG}" \
  --work-dir "${WORK_DIR}" \
  --manifest "${SHARD_DIR}/manifest.json" \
  --initial-checkpoint "${START_CKPT}" \
  --max-shards "${NUM_SHARDS}" \
  --aux-score-thresh 0.10 \
  --aux-cache-root "${AUX_ROOT}"

FINAL_SHARD="$(printf 'shard_%03d' "$((NUM_SHARDS - 1))")"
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
