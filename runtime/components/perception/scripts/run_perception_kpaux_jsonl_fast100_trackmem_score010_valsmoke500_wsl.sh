#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

JSONL=/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
TRAIN_PKL=/data/nuscene/perception-nuscenes_infos_train.pkl
VAL_PKL=/data/nuscene/perception-nuscenes_infos_val_smoke500.pkl
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500
SHARD_DIR="${WORK_DIR}/shards"
AUX_ROOT="${WORK_DIR}/aux_cache"

python tools/make_nuscenes_fast100_shards.py \
  --train-pkl "${TRAIN_PKL}" \
  --val-pkl "${VAL_PKL}" \
  --output-dir "${SHARD_DIR}" \
  --num-shards 100 \
  --train-max-samples 100 \
  --val-max-samples 500

VAL_SUBSET_PKL="$(SHARD_DIR="${SHARD_DIR}" python -c 'import json, os; print(json.load(open(os.path.join(os.environ["SHARD_DIR"], "manifest.json")))["val_subset_pkl"])')"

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

python tools/run_kpaux_jsonl_fast100.py \
  --config configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py \
  --work-dir "${WORK_DIR}" \
  --manifest "${SHARD_DIR}/manifest.json" \
  --initial-checkpoint work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth \
  --max-shards 100 \
  --aux-score-thresh 0.10
