#!/usr/bin/env bash
# Download raw dataset sources only. RGB/action preprocessing is separate.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../lib/common.sh"

DATASET="${DATASET:-ssv2}"       # ssv2 | rt1 | recon | loopnav
DATA_ROOT="${DATA_ROOT:-${ACT_LAM_DATA_ROOT:-$ACT_LAM_ROOT/datasets}}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
ACCEPT_LICENSE="${ACCEPT_LICENSE:-true}"
SOURCE_DIR="${SOURCE_DIR:-}"
SOURCE_URL="${SOURCE_URL:-}"

ARGS=("$DATASET" --data-root "$DATA_ROOT" --workers "$DOWNLOAD_WORKERS")
[[ "$ACCEPT_LICENSE" == true ]] && ARGS+=(--accept-license)
[[ -n "$SOURCE_DIR" ]] && ARGS+=(--source-dir "$SOURCE_DIR")
[[ -n "$SOURCE_URL" ]] && ARGS+=(--source-url "$SOURCE_URL")
cd "$ACT_LAM_ROOT"
exec "$PYTHON" "$ACT_LAM_ROOT/scripts/data/download_datasets.py" "${ARGS[@]}"
