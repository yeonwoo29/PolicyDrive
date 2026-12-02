#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

SRC_WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-score010-valsmoke500
WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-velhead-score010-valsmoke500
MANIFEST="${SRC_WORK_DIR}/shards/manifest.json"
AUX_ROOT="${SRC_WORK_DIR}/aux_cache"
START_CKPT="${SRC_WORK_DIR}/shard_095/epoch_1_ema.pth"

test -f "${MANIFEST}"
test -d "${AUX_ROOT}"
test -f "${START_CKPT}"

python tools/run_kpaux_jsonl_fast100.py \
  --config configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-velhead.py \
  --work-dir "${WORK_DIR}" \
  --manifest "${MANIFEST}" \
  --initial-checkpoint "${START_CKPT}" \
  --max-shards 30 \
  --aux-score-thresh 0.10 \
  --aux-cache-root "${AUX_ROOT}"
