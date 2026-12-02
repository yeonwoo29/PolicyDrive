#!/usr/bin/env bash
set -euo pipefail

cd /workspace/multiview/Perception

WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-slightstrong-score010-valsmoke500

while true; do
  clear || true
  echo "[Perception keypoint slightstrong training watcher]"
  date
  echo

  echo "== Running process =="
  timeout 3s ps -eo pid,stat,etime,cmd \
    | grep -E 'tools/(train|test)\.py|run_kpaux_jsonl_fast100|eval_nuscenes_subset' \
    | grep -v grep \
    || echo "No matching Perception train/eval process."
  echo

  echo "== Shard metrics =="
  if [ -f "${WORK_DIR}/shard_metrics_summary.json" ]; then
    python - "${WORK_DIR}/shard_metrics_summary.json" <<'PY'
import json
import sys

rows = json.load(open(sys.argv[1], encoding="utf-8"))
print("shard |   mAP    |   NDS    |  mATE   |  mASE   |  mAOE   |  mAVE   |  mAAE")
print("-" * 78)
for row in rows[-12:]:
    print(
        f"{row['shard']:>5} | "
        f"{row['mAP']:.6f} | "
        f"{row['NDS']:.6f} | "
        f"{row['mATE']:.6f} | "
        f"{row['mASE']:.6f} | "
        f"{row['mAOE']:.6f} | "
        f"{row['mAVE']:.6f} | "
        f"{row['mAAE']:.6f}"
    )
PY
  else
    echo "No metrics yet."
  fi
  echo

  latest="$(find "${WORK_DIR}" -maxdepth 1 -type d -name 'shard_*' | sort | tail -1 || true)"
  echo "== Latest shard =="
  echo "${latest:-none}"
  echo

  if [ -n "${latest}" ]; then
    for log in "${latest}/train.log" "${latest}/eval/test_format.log" "${latest}/eval/subset_eval.log"; do
      if [ -f "${log}" ]; then
        echo "--- ${log} ---"
        tail -n 60 "${log}"
        echo
      fi
    done
  fi

  echo "Refreshing every 10 seconds. Press Ctrl+C to stop this watcher only."
  sleep 10
done
