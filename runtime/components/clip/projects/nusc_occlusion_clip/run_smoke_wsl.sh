#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/workspace/multiview/CLIP"
PROJECT_ROOT="$REPO_ROOT/projects/nusc_occlusion_clip"
VENV_PATH="$REPO_ROOT/.venv-nusc-occlusion-clip"

cd "$REPO_ROOT"

if [[ ! -d "$VENV_PATH" ]]; then
  python3 -m venv "$VENV_PATH"
fi
source "$VENV_PATH/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$PROJECT_ROOT/requirements-wsl.txt"
python -m pip install -e "$REPO_ROOT"

python -m projects.nusc_occlusion_clip.data.inspect_dataset
python -m projects.nusc_occlusion_clip.data.build_or_recover_manifest
python -m projects.nusc_occlusion_clip.data.generate_multilabels --max-samples 160 --save-visualizations 8
python -m projects.nusc_occlusion_clip.data.split_dataset
pytest -q "$PROJECT_ROOT/tests"
python -m projects.nusc_occlusion_clip.training.train_multilabel_clip --epochs 1 --train-limit 96 --val-limit 32
python -m projects.nusc_occlusion_clip.training.eval_multilabel_clip --val-limit 32
python -m projects.nusc_occlusion_clip.training.inference

