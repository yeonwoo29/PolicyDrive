#!/usr/bin/env bash
set -euo pipefail

source "${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
conda activate 2ddet

cd /workspace/keypoint
python scripts/run_carfusion_nusc_bbox_to_kp.py "$@"
