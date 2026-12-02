#!/usr/bin/env bash
set -euo pipefail

cd /workspace/clip

EXP_NAME="${EXP_NAME:-multilabel_clip_nuscenes_resume_from_kitti_20260513}"
LOG_PATH="runs/checkpoints/${EXP_NAME}.log"
PID_PATH="runs/checkpoints/${EXP_NAME}.pid"

echo "[watch] exp_name=${EXP_NAME}"
echo "[watch] log=/workspace/clip/${LOG_PATH}"
if [[ -f "${PID_PATH}" ]]; then
  PID="$(cat "${PID_PATH}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "[watch] process is running: pid=${PID}"
  else
    echo "[watch] pid file exists but process is not running: pid=${PID}"
  fi
else
  echo "[watch] pid file not found: /workspace/clip/${PID_PATH}"
fi

echo "[watch] press Ctrl+C to stop watching only; training keeps running."
touch "${LOG_PATH}"
tail -n 80 -f "${LOG_PATH}"
