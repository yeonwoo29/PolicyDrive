#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-score020-nanfix

python tools/run_kpaux_jsonl_fast100.py \
  --config configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py \
  --work-dir "${WORK_DIR}" \
  --manifest "${WORK_DIR}/shards/manifest.json" \
  --initial-checkpoint work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth \
  --max-shards 100
