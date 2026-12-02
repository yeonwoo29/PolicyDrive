#!/usr/bin/env bash
set -euo pipefail

target="/workspace/policydrive/Planning-Nusc_command_free_v3/work_dirs/0709_vis/perception_better_all_rightcmd_condv3_nolegend/frames"
expected="/workspace/policydrive/Planning-Nusc_command_free_v3/work_dirs/0709_vis/perception_better_all_rightcmd_condv3_nolegend/frames"

real="$(readlink -f "$target")"
if [[ "$real" != "$expected" ]]; then
  echo "unexpected target: $real" >&2
  exit 1
fi

before="$(find "$real" -maxdepth 1 -type f -name "*.jpg" | wc -l)"
find "$real" -maxdepth 1 -type f -name "*.jpg" -delete
after="$(find "$real" -maxdepth 1 -type f -name "*.jpg" | wc -l)"

echo "deleted_before=$before remaining=$after"
