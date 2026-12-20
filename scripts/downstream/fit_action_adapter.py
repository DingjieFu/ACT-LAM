"""Train a generic raw-action to latent-action adapter warm-up."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.downstream.adapter_training import (  # noqa: E402
    ACTION_ADAPTER_WARMUP_EPOCHS,
    fit_action_adapter,
)
from act_lam.downstream.datasets import load_lazy_trajectories, load_trajectories  # noqa: E402
from act_lam.downstream.distributed import make_accelerator  # noqa: E402
from act_lam.downstream.runtime import load_downstream_runtime  # noqa: E402
from act_lam.utils.experiment_paths import resolve_child_run, write_provenance  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output directory. Defaults to a warm-up child of the source LAM run.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Warm-up checkpoint to resume. Restores adapter, optimizer, scheduler, "
            "scaler, RNG and completed epoch; defaults output to its parent directory."
        ),
    )
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument(
        "--window-length",
        "--seq-len",
        dest="window_length",
        type=int,
        default=None,
        help="Window length; omit it to use the full trajectory for warm-up.",
    )
    parser.add_argument(
        "--window-mode",
        choices=("full", "random_contiguous", "strided"),
        default=None,
        help="Warm-up window sampler. Defaults to full, or strided when a length is supplied.",
    )
    parser.add_argument("--windows-per-trajectory", type=int, default=1)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument(
        "--max-train-trajectories",
        type=int,
        default=None,
        help=(
            "Maximum train trajectories. Omit to use the complete train split; "
            "set explicitly for smoke tests or a bounded subset."
        ),
    )
    parser.add_argument(
        "--max-eval-trajectories",
        type=int,
        default=None,
        help=(
            "Maximum validation trajectories. Omit to use the complete validation "
            "split; set explicitly for smoke tests or a bounded subset."
        ),
    )
    parser.add_argument(
        "--trajectory-sampling",
        choices=("head", "random", "stratified"),
        default="stratified",
        help=(
            "Trajectory selection mode: head, uniform random without replacement, "
            "or stratified by task/noise. Omit max-trajectory flags to use the "
            "complete split."
        ),
    )
    parser.add_argument(
        "--stratify-by",
        default="task,noise_level",
        help="Comma-separated metadata keys used by stratified sampling.",
    )
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-eval-windows", type=int, default=None)
    parser.add_argument("--max-train-pairs", type=int, default=None)
    parser.add_argument("--max-eval-pairs", type=int, default=None)
    parser.add_argument(
        "--load-mode",
        choices=("lazy", "eager"),
        default="lazy",
        help="Epoch-based warm-up requires the lazy loader.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument(
        "--epochs",
        type=int,
        default=ACTION_ADAPTER_WARMUP_EPOCHS,
        help=(
            f"Warm-up epochs (default: {ACTION_ADAPTER_WARMUP_EPOCHS}). "
            "Use a smaller value for smoke tests; 3000 remains the DiLA-aligned "
            "formal setting."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--extraction-batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=("sgd", "adam", "adamw"), default="sgd")
    parser.add_argument("--scheduler", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument(
        "--wandb-enabled",
        action="store_true",
        help="Log warm-up metrics to Weights & Biases.",
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "ACT-LAM"),
        help="W&B project used when --wandb-enabled is set.",
    )
    parser.add_argument(
        "--wandb-run-name",
        default=None,
        help="Optional W&B run name; defaults to the warm-up output directory name.",
    )
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.load_mode != "lazy":
        raise ValueError(
            "ActionMLP warm-up uses flattened-pair epochs and requires "
            "--load-mode=lazy"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    accelerator = make_accelerator(args.precision, args.device)
    device = accelerator.device
    runtime = load_downstream_runtime(
        args.checkpoint,
        device=device,
        precision=args.precision,
        required_methods=("get_latent_actions",),
        freeze_model=True,
    )
    if args.resume_from is not None and args.output is None:
        output = args.resume_from.expanduser().resolve().parent
    else:
        output = args.output or resolve_child_run(
            runtime.checkpoint,
            "action_adapter_warmup",
            dataset=args.data_root.name,
        )
    common_data_config = {
        "root": str(args.data_root),
        "max_train_pairs": args.max_train_pairs,
        "max_eval_pairs": args.max_eval_pairs,
        "extraction_batch_size": args.extraction_batch_size,
    }
    group_keys = [item.strip() for item in args.stratify_by.split(",") if item.strip()]
    sampling = {"mode": args.trajectory_sampling, "group_keys": group_keys}
    train_data_config = {
        **common_data_config,
        "max_trajectories": args.max_train_trajectories,
        "trajectory_sampling": {**sampling, "seed": args.seed},
    }
    eval_data_config = {
        **common_data_config,
        "max_trajectories": args.max_eval_trajectories,
        "trajectory_sampling": {**sampling, "seed": args.seed + 1},
    }
    window_mode = args.window_mode or ("strided" if args.window_length is not None else "full")
    loader = load_lazy_trajectories
    train = loader(train_data_config, split=args.train_split)
    evaluation = loader(eval_data_config, split=args.eval_split)
    data_config = {
        **common_data_config,
        "max_train_trajectories": args.max_train_trajectories,
        "max_eval_trajectories": args.max_eval_trajectories,
        "trajectory_sampling": sampling,
    }
    config = {
        "seed": args.seed,
        "runtime": {
            "precision": args.precision,
            "num_processes": accelerator.num_processes,
        },
        "data": data_config,
        "warmup": {
            "window": {
                "length": args.window_length,
                "mode": window_mode,
                "stride": args.stride,
                "windows_per_trajectory": args.windows_per_trajectory,
            },
            "max_train_windows": args.max_train_windows,
            "max_eval_windows": args.max_eval_windows,
        },
        "adapter": {"hidden_dim": args.hidden_dim},
        "adaptation": {
            "epochs": args.epochs,
            "resume_from": str(args.resume_from.expanduser().resolve()) if args.resume_from else None,
            "batch_size": args.batch_size,
            "val_every_epochs": 100,
            "checkpoint_every_epochs": 100,
            "optimizer": {
                "name": args.optimizer,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
            },
            "scheduler": {"name": args.scheduler, "warmup_steps": args.warmup_steps},
        },
        "wandb": {
            "enabled": args.wandb_enabled,
            "project": args.wandb_project,
            "run_name": args.wandb_run_name,
        },
    }
    metrics = fit_action_adapter(
        runtime,
        train,
        evaluation,
        config,
        output_dir=output,
        accelerator=accelerator,
    )
    if accelerator.is_main_process:
        (output / "config.json").write_text(
            json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
        )
        (output / "runtime.json").write_text(
            json.dumps(runtime.metadata, indent=2, default=str) + "\n", encoding="utf-8"
        )
        write_provenance(
            output,
            runtime.checkpoint,
            "action_adapter_warmup",
            model_name=str(runtime.payload.get("model", {}).get("name", "unknown")),
        )
        print(json.dumps(metrics, indent=2, sort_keys=True))
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
