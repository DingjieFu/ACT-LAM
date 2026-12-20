#!/usr/bin/env bash
# Launch Visual Planning adaptation with one Accelerate process per GPU.
set -euo pipefail

ACT_LAM_ROOT="${ACT_LAM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-0}"
PRECISION="${PRECISION:-fp32}"

case "$PRECISION" in
  fp32) ACCELERATE_PRECISION=no ;;
  bf16|fp16) ACCELERATE_PRECISION="$PRECISION" ;;
  *) echo "PRECISION must be fp32, bf16, or fp16" >&2; exit 2 ;;
esac
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
  echo "NPROC_PER_NODE must be a positive integer" >&2
  exit 2
}

cd "$ACT_LAM_ROOT"
SCRIPT="scripts/downstream/run.py"
if (( NPROC_PER_NODE > 1 )); then
  exec "$PYTHON" -m accelerate.commands.launch \
    --multi_gpu --num_processes "$NPROC_PER_NODE" --num_machines 1 \
    --main_process_port "$MAIN_PROCESS_PORT" \
    --mixed_precision "$ACCELERATE_PRECISION" --dynamo_backend no \
    "$SCRIPT" --config-name downstream/visual_planning "$@" \
    "runtime.precision=$PRECISION"
fi
exec "$PYTHON" "$SCRIPT" --config-name downstream/visual_planning \
  "$@" "runtime.precision=$PRECISION"
