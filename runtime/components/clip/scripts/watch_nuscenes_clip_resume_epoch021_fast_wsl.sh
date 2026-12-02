#!/usr/bin/env bash
set -euo pipefail

cd /workspace/clip

EXP_NAME="${EXP_NAME:-multilabel_clip_nuscenes_resume_epoch021_fast_20260514}"
LOG_PATH="/workspace/clip/runs/checkpoints/${EXP_NAME}.log"
PID_PATH="/workspace/clip/runs/checkpoints/${EXP_NAME}.pid"

echo "[watch] exp_name=${EXP_NAME}"
if [[ -f "$PID_PATH" ]]; then
  echo "[watch] runner_pid=$(cat "$PID_PATH")"
fi

echo "[watch] matching training processes:"
pgrep -af "train_clip_multilabel.py.*${EXP_NAME}" || true

echo "[watch] gpu:"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
else
  echo "nvidia-smi not found"
fi

echo "[watch] tail -f ${LOG_PATH}"
touch "$LOG_PATH"
tail -n 80 -f "$LOG_PATH"
