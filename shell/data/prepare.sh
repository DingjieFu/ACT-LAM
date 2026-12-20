#!/usr/bin/env bash
# Convert already downloaded sources into resumable RGB/action shards.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../lib/common.sh"

DATASET="${DATASET:-ssv2}"       # ssv2 | rt1 | recon | loopnav
DATA_ROOT="${DATA_ROOT:-${ACT_LAM_DATA_ROOT:-$ACT_LAM_ROOT/datasets}}"
PREPARE_STAGE="${PREPARE_STAGE:-all}" # download | extract | finalize | all
PREPARE_WORKERS="${PREPARE_WORKERS:-8}"
MAX_EPISODES="${MAX_EPISODES:-}"
CAMERA_KEY="${CAMERA_KEY:-image}"
FRAMES_ROOT="${FRAMES_ROOT:-}"
SPLITS="${SPLITS:-train}"
MANIFEST_SPLITS="${MANIFEST_SPLITS:-}"
SPLIT_RATIO="${SPLIT_RATIO:-0.8}"
SAMPLE_DOWNSAMPLE_RATE="${SAMPLE_DOWNSAMPLE_RATE:-1}"
TRAIN_SAMPLE_DOWNSAMPLE_RATE="${TRAIN_SAMPLE_DOWNSAMPLE_RATE:-1}"
VAL_SAMPLE_DOWNSAMPLE_RATE="${VAL_SAMPLE_DOWNSAMPLE_RATE:-10}"
TEST_SAMPLE_DOWNSAMPLE_RATE="${TEST_SAMPLE_DOWNSAMPLE_RATE:-1}"
INCLUDE_POSE="${INCLUDE_POSE:-false}"
SPLIT_DIR="${SPLIT_DIR:-}"
if [[ -z "$MANIFEST_SPLITS" ]]; then
  if [[ "$DATASET" == ssv2 ]]; then
    MANIFEST_SPLITS="train validation test"
  else
    MANIFEST_SPLITS="train validation"
  fi
fi
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SOURCE_DIR="${SOURCE_DIR:-}"
SOURCE_URL="${SOURCE_URL:-}"

ARGS=("$DATASET" --stage "$PREPARE_STAGE" --data-root "$DATA_ROOT" --workers "$PREPARE_WORKERS"
      --camera-key "$CAMERA_KEY" --shard-index "$SHARD_INDEX" --num-shards "$NUM_SHARDS")
read -r -a SPLIT_ARGS <<< "$SPLITS"
ARGS+=(--splits "${SPLIT_ARGS[@]}")
read -r -a MANIFEST_SPLIT_ARGS <<< "$MANIFEST_SPLITS"
ARGS+=(--manifest-splits "${MANIFEST_SPLIT_ARGS[@]}")
[[ -n "$FRAMES_ROOT" ]] && ARGS+=(--frames-root "$FRAMES_ROOT")
ARGS+=(--split-ratio "$SPLIT_RATIO"
       --sample-downsample-rate "$SAMPLE_DOWNSAMPLE_RATE"
       --train-sample-downsample-rate "$TRAIN_SAMPLE_DOWNSAMPLE_RATE"
       --val-sample-downsample-rate "$VAL_SAMPLE_DOWNSAMPLE_RATE"
       --test-sample-downsample-rate "$TEST_SAMPLE_DOWNSAMPLE_RATE")
[[ "$INCLUDE_POSE" == "true" ]] && ARGS+=(--include-pose)
[[ -n "$SPLIT_DIR" ]] && ARGS+=(--split-dir "$SPLIT_DIR")
[[ -n "$MAX_EPISODES" ]] && ARGS+=(--max-episodes "$MAX_EPISODES")
[[ -n "$SOURCE_DIR" ]] && ARGS+=(--source-dir "$SOURCE_DIR")
[[ -n "$SOURCE_URL" ]] && ARGS+=(--source-url "$SOURCE_URL")
cd "$ACT_LAM_ROOT"
exec "$PYTHON" "$ACT_LAM_ROOT/scripts/data/prepare_datasets.py" "${ARGS[@]}"
