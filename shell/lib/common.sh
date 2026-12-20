#!/usr/bin/env bash
# Shared shell settings. Task-specific settings belong in the caller or Hydra.

ACT_LAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ACT_LAM_PYTHON:-python}"

# Resource roots are read by configs/paths.yaml. Export them before calling a
# launcher, for example:
#   export ACT_LAM_DATA_ROOT=/path/to/datasets
#   export ACT_LAM_MODEL_ROOT=/path/to/models
#   export ACT_LAM_EXPERIMENT_ROOT=/path/to/experiments

# Required by PyTorch deterministic CUDA algorithms.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

# Optional Google Cloud CLI used by the RT-1 download.
if [[ -n "${ACT_LAM_TOOLS_ROOT:-}" ]]; then
  ACT_LAM_CLOUD_SDK_BIN="$ACT_LAM_TOOLS_ROOT/google-cloud-sdk/bin"
  if [[ -x "$ACT_LAM_CLOUD_SDK_BIN/gsutil" || -x "$ACT_LAM_CLOUD_SDK_BIN/gcloud" ]]; then
    export PATH="$ACT_LAM_CLOUD_SDK_BIN:$PATH"
  fi
fi
