#!/usr/bin/env bash
# Download VP2 downstream sources without touching canonical pretraining data.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../lib/common.sh"

DATA_ROOT="${DATA_ROOT:-${ACT_LAM_DATA_ROOT:-$ACT_LAM_ROOT/datasets}}"
VP2_ENVIRONMENT="${VP2_ENVIRONMENT:-all}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
INCLUDE_ROBODESK_TRAINING="${INCLUDE_ROBODESK_TRAINING:-false}"

ARGS=(
  --data-root "$DATA_ROOT"
  --environment "$VP2_ENVIRONMENT"
  --workers "$DOWNLOAD_WORKERS"
)
[[ "$INCLUDE_ROBODESK_TRAINING" == true ]] && ARGS+=(--include-robodesk-training)

cd "$ACT_LAM_ROOT"
exec "$PYTHON" "$ACT_LAM_ROOT/scripts/data/download_vp2.py" "${ARGS[@]}"
