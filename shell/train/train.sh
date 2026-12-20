#!/usr/bin/env bash
# Pretrain ACT-LAM with teacher forcing (configs/train/teacher_forcing.yaml).
# Example: GPU_IDS=0,1,2,3 NPROC_PER_NODE=4 bash shell/train/train.sh
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../lib/common.sh"

GPU_IDS="${GPU_IDS:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MAX_STEPS="${MAX_STEPS:-}"           # empty keeps the YAML default (50000)
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-}"
RESUME_FROM="${RESUME_FROM:-}"
WANDB_ENABLED="${WANDB_ENABLED:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-ACT-LAM}"
RUN_NAME="${RUN_NAME:-act_lam_teacher_forcing-$(date +%Y%m%d-%H%M%S)}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${ACT_LAM_EXPERIMENT_ROOT:-$ACT_LAM_ROOT/experiments}}"
HYDRA_OVERRIDES="${HYDRA_OVERRIDES:-}"   # e.g. "data.batch_size=4"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

OVERRIDES=(
  "wandb.enabled=$WANDB_ENABLED"
  "wandb.project=$WANDB_PROJECT"
  "wandb.run_name=$RUN_NAME"
  "hydra.run.dir=$EXPERIMENT_ROOT/$RUN_NAME"
)
[[ -n "$MAX_STEPS" ]] && OVERRIDES+=("training.max_steps=$MAX_STEPS")
[[ -n "$GLOBAL_BATCH_SIZE" ]] && OVERRIDES+=("training.global_batch_size=$GLOBAL_BATCH_SIZE")
[[ -n "$RESUME_FROM" ]] && OVERRIDES+=("training.resume_from=$RESUME_FROM")
if [[ -n "$HYDRA_OVERRIDES" ]]; then
  read -r -a EXTRA_OVERRIDES <<< "$HYDRA_OVERRIDES"
  OVERRIDES+=("${EXTRA_OVERRIDES[@]}")
fi

SCRIPT="$ACT_LAM_ROOT/scripts/train/train_lam.py"
cd "$ACT_LAM_ROOT"
if (( NPROC_PER_NODE > 1 )); then
  exec "$PYTHON" -m accelerate.commands.launch \
    --multi_gpu --num_processes "$NPROC_PER_NODE" --num_machines 1 \
    --mixed_precision no --dynamo_backend no "$SCRIPT" "${OVERRIDES[@]}" "$@"
fi
exec "$PYTHON" "$SCRIPT" "${OVERRIDES[@]}" "$@"
