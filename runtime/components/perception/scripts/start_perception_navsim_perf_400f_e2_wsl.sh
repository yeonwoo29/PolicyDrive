#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate perception

cd /workspace/multiview/Perception

WORK_DIR=work_dirs/perception-r50-navsim-perf-400f-e2
mkdir -p "${WORK_DIR}"

nohup python tools/train.py \
  configs/perception/perception-r50-navsim-perf.py \
  --work-dir "${WORK_DIR}" \
  --gpu-id 0 \
  > "${WORK_DIR}/train_stdout.log" 2>&1 &

echo "$!" > "${WORK_DIR}/train.pid"
echo "started $(cat "${WORK_DIR}/train.pid")"
