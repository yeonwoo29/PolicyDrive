#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="$(cd "${RUN_DIR}/.." && pwd)"
BUNDLE_ROOT="$(cd "${RUNTIME_ROOT}/.." && pwd)"
COMPONENT_ROOT="${RUNTIME_ROOT}/components"

CONFIG_FILE="${BUNDLE_CONFIG:-${RUNTIME_ROOT}/bundle_config.env}"
if [[ -f "${CONFIG_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
fi

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export WORK_ROOT="${WORK_ROOT:-${RUNTIME_ROOT}/work}"
export KEYPOINT_ROOT="${COMPONENT_ROOT}/keypoint"
export CLIP_ROOT="${COMPONENT_ROOT}/clip"
export PERCEPTION_ROOT="${COMPONENT_ROOT}/Perception"
export PLANNING_ROOT="${COMPONENT_ROOT}/Planning"
export PROMPT_FILE="${CLIP_ROOT}/scripts/clip_occlusion_prompts_13.txt"
export AE_SCRIPT_ROOT="${CLIP_ROOT}/scripts/clip_gated_autoencoder"

mkdir -p "${WORK_ROOT}"

require_var() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "[error] Required variable is empty: ${name}" >&2
    echo "[hint] Copy runtime/bundle_config.env.example to runtime/bundle_config.env." >&2
    exit 2
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[error] Required file does not exist: ${path}" >&2
    exit 2
  fi
}

conda_run() {
  local env_name="$1"
  shift
  conda run --no-capture-output -n "${env_name}" "$@"
}

