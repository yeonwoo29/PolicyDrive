#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

JSONL=/workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-score020-nanfix
SHARD_DIR="${WORK_DIR}/shards"
AUX_ROOT="${WORK_DIR}/aux_cache"

python tools/make_nuscenes_fast100_shards.py \
  --train-pkl /data/nuscene/perception-nuscenes_infos_train.pkl \
  --val-pkl /data/nuscene/perception-nuscenes_infos_val.pkl \
  --output-dir "${SHARD_DIR}" \
  --num-shards 100 \
  --train-max-samples 100 \
  --val-max-samples 20

python tools/build_kp_aux_cache_from_bbox_keypoint_jsonl.py \
  --jsonl "${JSONL}" \
  --output-root "${AUX_ROOT}" \
  --infos-pkl "${SHARD_DIR}"/train_shards/*.pkl "${SHARD_DIR}"/val_subset_20.pkl \
  --min-bbox-score 0.20 \
  --min-keypoint-score 0.0 \
  --topk 20 \
  --score-mode bbox \
  --add-prev-frame-features \
  --prev-match-iou 0.10 \
  --prev-match-center-ratio 0.35 \
  --prev-max-time-gap-sec 1.5 \
  --empty-for-missing

python tools/run_kpaux_jsonl_fast100.py \
  --config configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py \
  --work-dir "${WORK_DIR}" \
  --manifest "${SHARD_DIR}/manifest.json" \
  --initial-checkpoint work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth \
  --max-shards 100
