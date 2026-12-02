#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

SRC_WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-fast100-ft-lr2e5-valsmoke500
MANIFEST="${SRC_WORK_DIR}/shards/manifest.json"
START_CKPT=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth

test -f "${MANIFEST}"
test -f "${START_CKPT}"

python tools/run_perception_fast100.py \
  --config configs/perception/perception-r50-nuimage-cbgs-fast100-ft-lr2e5.py \
  --work-dir "${WORK_DIR}" \
  --manifest "${MANIFEST}" \
  --initial-checkpoint "${START_CKPT}" \
  --max-shards 30
