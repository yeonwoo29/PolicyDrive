#!/usr/bin/env bash
set -euo pipefail

cd /workspace/multiview/Perception

WORK_DIR=/workspace/multiview/Perception/work_dirs/perception-r50-nuimage-cbgs-kpaux-trackmem-longtrain-12k-b2-score010

while true; do
  clear || true
  echo "[Perception keypoint longtrain 12k b2 watcher]"
  date
  echo

  echo "== GPU =="
  timeout 5s nvidia-smi || true
  echo

  echo "== Running Perception processes =="
  timeout 3s ps -eo pid,stat,etime,cmd \
    | grep -E 'tools/(train|test)\.py|run_kpaux_jsonl_fast100|eval_nuscenes_subset|build_kp_aux_cache|make_nuscenes_fast100' \
    | grep -v grep \
    || echo "No matching Perception process."
  echo

  echo "== Aux cache summary =="
  if [ -f "${WORK_DIR}/aux_cache/summary.json" ]; then
    cat "${WORK_DIR}/aux_cache/summary.json"
  else
    echo "Aux cache is not finished yet."
  fi
  echo

  echo "== Shard metrics =="
  if [ -f "${WORK_DIR}/shard_metrics_summary.json" ]; then
    python - "${WORK_DIR}/shard_metrics_summary.json" <<'PY'
import json
import sys

rows = json.load(open(sys.argv[1], encoding="utf-8"))
print("shard | samples |   mAP    |   NDS    |  mATE   |  mASE   |  mAOE   |  mAVE   |  mAAE")
print("-" * 88)
for row in rows[-12:]:
    print(
        f"{row['shard']:>5} | "
        f"{row['train_samples']:>7} | "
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
    echo "No shard metrics yet."
  fi
  echo

  echo "== Full-val metrics =="
  if [ -f "${WORK_DIR}/eval_full/full_val/metrics_summary.json" ]; then
    python - "${WORK_DIR}/eval_full/full_val/metrics_summary.json" <<'PY'
import json
import sys

s = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"mAP  {s['mean_ap']:.6f}")
print(f"NDS  {s['nd_score']:.6f}")
print(f"mATE {s['tp_errors']['trans_err']:.6f}")
print(f"mASE {s['tp_errors']['scale_err']:.6f}")
print(f"mAOE {s['tp_errors']['orient_err']:.6f}")
print(f"mAVE {s['tp_errors']['vel_err']:.6f}")
print(f"mAAE {s['tp_errors']['attr_err']:.6f}")
PY
  else
    echo "Full-val result is not available yet."
  fi
  echo

  latest="$(find "${WORK_DIR}" -maxdepth 1 -type d -name 'shard_*' 2>/dev/null | sort | tail -1 || true)"
  echo "== Latest log =="
  echo "${latest:-none}"
  if [ -n "${latest}" ]; then
    for log in "${latest}/train.log" "${latest}/eval/test_format.log" "${latest}/eval/subset_eval.log"; do
      if [ -f "${log}" ]; then
        echo
        echo "--- ${log} ---"
        tail -n 60 "${log}"
      fi
    done
  fi
  echo
  echo "Refreshing every 10 seconds. Press Ctrl+C to stop this watcher only."
  sleep 10
done
