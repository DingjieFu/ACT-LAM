"""Joint raw-action adaptation for an offline Visual Planning handoff.

This module does not implement an environment planner.  It adapts raw actions
to a pretrained LAM latent-action space and optionally fine-tunes the LAM
dynamics against the observed trajectory rollout.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from accelerate import Accelerator
from torch import nn

from .adapter_training import checkpoint_sha256, load_adapter_checkpoint
from .adapters import ActionMLP
from .datasets import LazyTrajectory, Trajectory
from .feature_extractor import (
    EncodedActionWindow,
    WindowRef,
    build_window_refs,
    extract_action_windows,
    load_window_batch,
    resolve_window_config,
)
from .distributed import (
    grad_scaler,
    make_accelerator,
    reduce_scalar,
    resolve_accumulation_steps,
    shard_items,
)
from .runtime import DownstreamRuntime, load_downstream_runtime
from act_lam.training.optimizers import build_optimizer


BUILTIN_ADAPTATION_LOSSES = ("adapter_mse", "rollout_state_mse")


class _JointAdaptationModule(nn.Module):
    """Expose adapter plus the complete LAM rollout as one DDP forward."""

    def __init__(self, model: nn.Module, adapter: ActionMLP) -> None:
        super().__init__()
        self.model = model
        self.adapter = adapter

    def forward(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, Any]:
        predicted = self.adapter(actions)
        rollout = self.model.rollout_from_context(states[:, 0], predicted)
        return predicted, rollout


def _value(config: Mapping[str, Any], name: str, default: Any) -> Any:
    value = config.get(name, default)
    return default if value is None else value


def _init_wandb(
    config: Mapping[str, Any],
    output_dir: Path | None,
    accelerator: Accelerator,
    metadata: Mapping[str, Any],
) -> Any | None:
    """Initialize optional main-process-only adaptation logging."""

    adaptation_cfg = config.get("adaptation", {})
    if not isinstance(adaptation_cfg, Mapping):
        adaptation_cfg = {}
    wandb_cfg = adaptation_cfg.get("wandb", {})
    if not isinstance(wandb_cfg, Mapping) or not bool(wandb_cfg.get("enabled", False)):
        return None
    if not accelerator.is_main_process:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging is enabled but wandb is not installed in the lam environment"
        ) from exc
    default_name = (
        f"adaptation-{output_dir.name}" if output_dir is not None else "adaptation"
    )
    run_name = wandb_cfg.get("run_name") or default_name
    run_config = {"task": "visual_planning", **dict(config), **dict(metadata)}
    return wandb.init(
        project=str(wandb_cfg.get("project", "ACT-LAM")),
        name=str(run_name),
        config=run_config,
        dir=str(output_dir) if output_dir is not None else None,
    )


def _validate_loss_weights(
    model: nn.Module, configured: Any
) -> dict[str, float]:
    if configured is None:
        configured = {"adapter_mse": 1.0, "rollout_state_mse": 1.0}
    if not isinstance(configured, Mapping) or not configured:
        raise ValueError("adaptation.loss_weights must be a non-empty mapping")
    del model
    available = set(BUILTIN_ADAPTATION_LOSSES)
    weights: dict[str, float] = {}
    unknown: list[str] = []
    for raw_name, raw_weight in configured.items():
        name = str(raw_name)
        if name not in available:
            unknown.append(name)
            continue
        weight = float(raw_weight)
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"adaptation loss weight for {name!r} must be finite and non-negative")
        weights[name] = weight
    if unknown:
        raise ValueError(
            f"Unknown adaptation loss(es): {sorted(unknown)}. "
            f"Available losses: {sorted(available)}"
        )
    if not any(weight > 0.0 for weight in weights.values()):
        raise ValueError("At least one adaptation loss weight must be positive")
    return weights


def _forward_dynamics_module(model: nn.Module) -> nn.Module:
    """Return the AT-FDM, the only LAM module updated during joint adaptation."""

    module = getattr(model, "fdm", None)
    if isinstance(module, nn.Module):
        return module
    raise ValueError("Visual Planning adaptation requires model.fdm; IDM parameters are never adapted.")


def _compute_adaptation_losses(
    runtime: DownstreamRuntime,
    states: torch.Tensor,
    targets: torch.Tensor,
    predicted: torch.Tensor,
    requested_losses: Sequence[str] | None = None,
    rollout: Any | None = None,
) -> dict[str, torch.Tensor]:
    if rollout is None:
        rollout = runtime.model.rollout_from_context(states[:, 0], predicted)
    losses = {
        "adapter_mse": nn.functional.mse_loss(predicted, targets),
        # The context frame is copied exactly and is not part of the dynamics loss.
        "rollout_state_mse": nn.functional.mse_loss(
            rollout.rollout_states[:, 1:], states[:, 1:]
        ),
    }
    del requested_losses
    return losses


def _weighted_loss(losses: Mapping[str, torch.Tensor], weights: Mapping[str, float]) -> torch.Tensor:
    missing = sorted(set(weights) - set(losses))
    if missing:
        raise ValueError(f"Configured adaptation loss was not produced: {missing}")
    total = sum(weights[name] * losses[name] for name in weights)
    if not isinstance(total, torch.Tensor) or total.ndim != 0:
        raise ValueError("Weighted adaptation loss must be a scalar tensor")
    if not torch.isfinite(total).all():
        raise FloatingPointError("Weighted adaptation loss is not finite")
    return total


def _batch(
    windows: Sequence[EncodedActionWindow], device: torch.device
) -> tuple[torch.Tensor, ...]:
    # Latent extraction runs under inference_mode. Clone here so the states
    # fed to a trainable FDM are ordinary tensors that autograd may save.
    states = torch.stack([window.states for window in windows]).clone().to(device)
    actions = torch.stack([window.actions for window in windows]).clone().to(device)
    targets = torch.stack([window.latent_actions for window in windows]).clone().to(device)
    return states, actions, targets


def _materialize_inference_caches(module: nn.Module) -> None:
    """Turn lazy tensors created during inference-only extraction into normal tensors."""

    for child in module.modules():
        for name, value in list(vars(child).items()):
            if isinstance(value, torch.Tensor) and value.is_inference():
                setattr(child, name, value.clone())
        for name, value in list(child._buffers.items()):
            if isinstance(value, torch.Tensor) and value.is_inference():
                child._buffers[name] = value.clone()


def _batches(
    windows: Sequence[EncodedActionWindow],
    batch_size: int,
    generator: torch.Generator,
    *,
    shuffle: bool,
):
    if not windows:
        return
    order = (
        torch.randperm(len(windows), generator=generator)
        if shuffle
        else torch.arange(len(windows))
    )
    for begin in range(0, len(windows), batch_size):
        selected = [windows[int(index)] for index in order[begin : begin + batch_size]]
        yield selected


def _scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    warmup_steps: int,
    max_steps: int,
):
    name = str(name).lower()
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    if name != "cosine":
        raise ValueError("adaptation.scheduler.name must be one of: constant, cosine")

    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if max_steps <= warmup_steps:
            return 1.0
        progress = min(
            1.0,
            max(0.0, float(step - warmup_steps) / float(max_steps - warmup_steps)),
        )
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].detach().cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"].detach().cpu())


def _save_checkpoint(
    path: Path,
    runtime: DownstreamRuntime,
    adapter: ActionMLP,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    config: Mapping[str, Any],
    step: int,
    best_val: float,
    metrics: Mapping[str, Any],
    source_checkpoint: str,
    source_checkpoint_sha256: str | None,
    scaler: Any | None = None,
) -> None:
    payload = dict(runtime.payload)
    payload.update(
        {
            "model_state": runtime.model.state_dict(),
            "adapter_state": adapter.state_dict(),
            "adapter": {
                "action_dim": adapter.action_dim,
                "latent_dim": adapter.latent_dim,
                "hidden_dim": int(config["adapter"]["hidden_dim"]),
            },
            "adaptation": {
                "step": int(step),
                "best_val": float(best_val),
                "source_checkpoint": str(source_checkpoint),
                "source_checkpoint_sha256": source_checkpoint_sha256,
            },
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else {},
            "runtime_state": _rng_state(),
            "adaptation_config": dict(config),
            "metrics": dict(metrics),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def _evaluate(
    runtime: DownstreamRuntime,
    adapter: ActionMLP,
    windows: Sequence[EncodedActionWindow],
    batch_size: int,
    generator: torch.Generator,
    loss_weights: Mapping[str, float],
) -> dict[str, float]:
    adapter.eval()
    runtime.model.eval()
    collected: dict[str, list[torch.Tensor]] = {}
    for selected in _batches(windows, batch_size, generator, shuffle=False):
        states, actions, targets = _batch(selected, runtime.device)
        with runtime.autocast():
            predicted = adapter(actions)
            losses = _compute_adaptation_losses(
                runtime, states, targets, predicted, loss_weights
            )
        for name, value in losses.items():
            collected.setdefault(name, []).append(value.float().cpu())
    if not collected:
        raise ValueError("No validation windows were available for visual planning")
    metrics = {
        name: float(torch.stack(values).mean())
        for name, values in collected.items()
    }
    metrics["validation_loss"] = float(
        sum(loss_weights[name] * metrics[name] for name in loss_weights)
    )
    metrics.update({
        "num_windows": float(len(windows)),
    })
    return metrics


def _ref_batches(
    refs: Sequence[WindowRef],
    batch_size: int,
    generator: torch.Generator,
    *,
    shuffle: bool,
):
    if not refs:
        return
    order = (
        torch.randperm(len(refs), generator=generator)
        if shuffle
        else torch.arange(len(refs))
    )
    for begin in range(0, len(refs), batch_size):
        yield [refs[int(index)] for index in order[begin : begin + batch_size]]


@torch.no_grad()
def _evaluate_lazy(
    runtime: DownstreamRuntime,
    target_runtime: DownstreamRuntime,
    adapter: ActionMLP,
    refs: Sequence[WindowRef],
    batch_size: int,
    generator: torch.Generator,
    loss_weights: Mapping[str, float],
) -> dict[str, float]:
    adapter.eval()
    runtime.model.eval()
    collected: dict[str, list[torch.Tensor]] = {}
    for selected in _ref_batches(refs, batch_size, generator, shuffle=False):
        states, _actions, targets = load_window_batch(target_runtime, selected)
        with runtime.autocast():
            predicted = adapter(_actions)
            losses = _compute_adaptation_losses(
                runtime, states, targets, predicted, loss_weights
            )
        for name, value in losses.items():
            collected.setdefault(name, []).append(value.float().cpu())
    if not collected:
        raise ValueError("No validation windows were available for visual planning")
    metrics = {
        name: float(torch.stack(values).mean())
        for name, values in collected.items()
    }
    metrics["validation_loss"] = float(
        sum(loss_weights[name] * metrics[name] for name in loss_weights)
    )
    metrics["num_windows"] = float(len(refs))
    return metrics


def run_visual_planning(
    runtime: DownstreamRuntime,
    train_trajectories: Sequence[Trajectory],
    eval_trajectories: Sequence[Trajectory],
    config: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    accelerator: Accelerator | None = None,
) -> dict[str, Any]:
    """Run the single supported joint action-adaptation workflow."""

    data_cfg = config.get("data", {})
    if not isinstance(data_cfg, Mapping):
        data_cfg = {}
    adaptation_cfg = config.get("adaptation", {})
    if not isinstance(adaptation_cfg, Mapping):
        raise ValueError("adaptation must be a mapping")
    batch_size = int(_value(adaptation_cfg, "batch_size", 10))
    if batch_size <= 0:
        raise ValueError("adaptation.batch_size must be positive")
    global_batch_value = adaptation_cfg.get("global_batch_size")
    global_batch_size = (
        None if global_batch_value is None else int(global_batch_value)
    )
    accumulation_value = adaptation_cfg.get("gradient_accumulation_steps")
    configured_accumulation = (
        None if accumulation_value is None else int(accumulation_value)
    )
    if accelerator is None:
        configured_world_size = int(os.environ.get("WORLD_SIZE", "1"))
        accumulation = resolve_accumulation_steps(
            global_batch_size,
            batch_size,
            configured_world_size,
            configured_accumulation,
        )
        accelerator = make_accelerator(
            runtime.precision,
            str(runtime.device),
            gradient_accumulation_steps=accumulation,
        )
    accumulation = resolve_accumulation_steps(
        global_batch_size,
        batch_size,
        accelerator.num_processes,
        configured_accumulation,
    )
    # ``run.py`` normally creates the accelerator with this value.  Keep the
    # direct Python API correct as well, and account for a launcher whose
    # actual world size differs from the environment hint.
    if accelerator.gradient_state.num_steps != accumulation:
        accelerator.gradient_state.num_steps = accumulation
    window_cfg = resolve_window_config(
        config,
        "adaptation",
        default_mode="random_contiguous",
        default_length=16,
    )
    seed = int(_value(config, "seed", 42))
    target_runtime = runtime
    resume_path = _value(adaptation_cfg, "resume_from", None)
    saved_source_checkpoint: str | None = None
    if resume_path:
        saved_adaptation = runtime.payload.get("adaptation", {})
        source_path = (
            saved_adaptation.get("source_checkpoint")
            if isinstance(saved_adaptation, Mapping)
            else None
        )
        if not source_path:
            raise ValueError(
                "adaptation.resume_from checkpoint does not record its source_checkpoint"
            )
        source_path = Path(str(source_path)).expanduser()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"The source checkpoint recorded by adaptation.resume_from is missing: {source_path}"
            )
        saved_source_checkpoint = str(source_path)
        target_runtime = load_downstream_runtime(
            source_path,
            device=runtime.device,
            precision=runtime.precision,
            required_methods=("get_latent_actions", "rollout_from_context"),
            freeze_model=True,
        )
    lazy_mode = bool(train_trajectories) and isinstance(train_trajectories[0], LazyTrajectory)
    if lazy_mode:
        if not all(isinstance(item, LazyTrajectory) for item in train_trajectories):
            raise TypeError("Lazy visual planning requires lazy train trajectories")
        if not all(isinstance(item, LazyTrajectory) for item in eval_trajectories):
            raise TypeError("Lazy visual planning requires lazy validation trajectories")
        train_windows = build_window_refs(
            train_trajectories,
            seq_len=window_cfg["length"],
            stride=window_cfg["stride"],
            mode=window_cfg["mode"],
            windows_per_trajectory=window_cfg["windows_per_trajectory"],
            seed=seed,
            max_windows=window_cfg["max_train_windows"],
        )
        eval_windows = build_window_refs(
            eval_trajectories,
            seq_len=window_cfg["length"],
            stride=window_cfg["stride"],
            mode=window_cfg["mode"],
            windows_per_trajectory=window_cfg["windows_per_trajectory"],
            seed=seed + 1,
            max_windows=window_cfg["max_eval_windows"],
        )
    else:
        train_windows = extract_action_windows(
            target_runtime,
            train_trajectories,
            seq_len=window_cfg["length"],
            stride=window_cfg["stride"],
            mode=window_cfg["mode"],
            windows_per_trajectory=window_cfg["windows_per_trajectory"],
            seed=seed,
            max_windows=window_cfg["max_train_windows"],
        )
        eval_windows = extract_action_windows(
            target_runtime,
            eval_trajectories,
            seq_len=window_cfg["length"],
            stride=window_cfg["stride"],
            mode=window_cfg["mode"],
            windows_per_trajectory=window_cfg["windows_per_trajectory"],
            seed=seed + 1,
            max_windows=window_cfg["max_eval_windows"],
        )
    train_windows = shard_items(train_windows, accelerator)
    eval_windows = shard_items(eval_windows, accelerator)
    _materialize_inference_caches(target_runtime.model)
    _materialize_inference_caches(runtime.model)
    if not train_windows:
        raise ValueError("No training windows were available for visual planning")
    if not eval_windows:
        raise ValueError("No validation windows were available for visual planning")

    loss_weights = _validate_loss_weights(
        runtime.model, adaptation_cfg.get("loss_weights")
    )

    if lazy_mode:
        _states, first_actions, first_targets = load_window_batch(
            target_runtime, train_windows[:1]
        )
        # Some LAMs lazily create rotary/attention caches during their first
        # inference-only forward.  Materialize those caches after that forward
        # so the subsequent trainable FDM pass can save them for backward.
        _materialize_inference_caches(target_runtime.model)
        _materialize_inference_caches(runtime.model)
        action_dim = int(first_actions.shape[-1])
        latent_dim = int(first_targets.shape[-1])
        del _states, first_actions, first_targets
    else:
        action_dim = int(train_windows[0].actions.shape[-1])
        latent_dim = int(train_windows[0].latent_actions.shape[-1])
    adapter_cfg = config.get("adapter", {})
    if not isinstance(adapter_cfg, Mapping):
        adapter_cfg = {}
    adapter = ActionMLP(
        action_dim,
        latent_dim,
        hidden_dim=int(_value(adapter_cfg, "hidden_dim", 256)),
    ).to(runtime.device)
    adapter_init_from = _value(adapter_cfg, "init_from", None)
    if adapter_init_from:
        load_adapter_checkpoint(adapter, adapter_init_from, map_location=runtime.device)

    runtime.representation.requires_grad_(False)
    runtime.model.requires_grad_(False)
    runtime.model.eval()
    fdm = _forward_dynamics_module(runtime.model)
    fdm.requires_grad_(True)
    fdm.train()
    parameters = list(adapter.parameters())
    parameters.extend(parameter for parameter in fdm.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("Visual Planning adaptation found no trainable adapter/FDM parameters")
    optimizer_cfg = adaptation_cfg.get("optimizer", {})
    if not isinstance(optimizer_cfg, Mapping):
        optimizer_cfg = {}
    optimizer = build_optimizer(parameters, optimizer_cfg)
    joint_module = _JointAdaptationModule(runtime.model, adapter)
    joint_module, optimizer = accelerator.prepare(joint_module, optimizer)
    max_steps = int(_value(adaptation_cfg, "max_steps", 3000))
    if max_steps <= 0:
        raise ValueError("adaptation.max_steps must be positive")
    periodic_checkpoint_every_steps = int(
        _value(adaptation_cfg, "periodic_checkpoint_every_steps", 1000)
    )
    if periodic_checkpoint_every_steps < 0:
        raise ValueError(
            "adaptation.periodic_checkpoint_every_steps must be non-negative"
        )
    scheduler_cfg = adaptation_cfg.get("scheduler", {})
    if not isinstance(scheduler_cfg, Mapping):
        scheduler_cfg = {}
    scheduler = _scheduler(
        optimizer,
        str(_value(scheduler_cfg, "name", "constant")),
        int(_value(scheduler_cfg, "warmup_steps", 0)),
        max_steps,
    )
    generator = torch.Generator().manual_seed(seed)
    eval_generator = torch.Generator().manual_seed(seed + 1)

    start_step = 0
    best_val = float("inf")
    if resume_path:
        checkpoint = torch.load(Path(str(resume_path)).expanduser(), map_location=runtime.device, weights_only=False)
        if not isinstance(checkpoint, Mapping) or "adapter_state" not in checkpoint:
            raise ValueError("adaptation.resume_from must point to an adaptation checkpoint")
        adapter.load_state_dict(checkpoint["adapter_state"])
        runtime.model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler = grad_scaler(accelerator)
        if scaler is not None and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        adaptation_state = checkpoint.get("adaptation", {})
        if isinstance(adaptation_state, Mapping):
            start_step = int(adaptation_state.get("step", 0))
            best_val = float(adaptation_state.get("best_val", float("inf")))
        if isinstance(checkpoint.get("runtime_state"), Mapping):
            _restore_rng(checkpoint["runtime_state"])
        if start_step >= max_steps:
            raise ValueError(f"Adaptation checkpoint step {start_step} is not below max_steps={max_steps}")

    source_checkpoint = str(
        _value(adaptation_cfg, "init_from", saved_source_checkpoint or runtime.checkpoint)
    )
    source_checkpoint_hash = checkpoint_sha256(source_checkpoint)
    checkpoint_dir = Path(output_dir) if output_dir is not None else None
    wandb_run = _init_wandb(
        config,
        checkpoint_dir,
        accelerator,
        {
            "freeze_representation": True,
            "freeze_idm": True,
            "trainable_module": type(fdm).__name__,
            "action_dim": action_dim,
            "latent_dim": latent_dim,
            "batch_size": batch_size,
            "world_size": accelerator.num_processes,
            "gradient_accumulation_steps": accumulation,
            "global_batch_size": batch_size * accelerator.num_processes * accumulation,
            "loss_weights": dict(loss_weights),
        },
    )
    last_metrics: dict[str, Any] = {}
    optimizer_updates = start_step
    optimizer.zero_grad(set_to_none=True)
    pending_losses: list[dict[str, torch.Tensor]] = []
    while optimizer_updates < max_steps:
        joint_module.train()
        runtime.model.eval()
        fdm.train()
        if lazy_mode:
            selected = next(_ref_batches(train_windows, batch_size, generator, shuffle=True))
            states, actions, targets = load_window_batch(target_runtime, selected)
        else:
            selected = next(_batches(train_windows, batch_size, generator, shuffle=True))
            states, actions, targets = _batch(selected, runtime.device)
        did_update = False
        with accelerator.accumulate(joint_module):
            with runtime.autocast():
                predicted, rollout = joint_module(states, actions)
                losses = _compute_adaptation_losses(
                    runtime,
                    states,
                    targets,
                    predicted,
                    loss_weights,
                    rollout=rollout,
                )
                loss = _weighted_loss(losses, loss_weights)
            accelerator.backward(loss)
            pending_losses.append(
                {name: value.detach() for name, value in losses.items()}
            )
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_updates += 1
                did_update = True
                completed_losses = pending_losses
                pending_losses = []

        if not did_update:
            continue

        step = optimizer_updates
        mean_losses = {
            name: torch.stack([item[name] for item in completed_losses]).mean()
            for name in completed_losses[0]
        }
        mean_loss = sum(loss_weights[name] * mean_losses[name] for name in loss_weights)
        wandb_payload = {
            "step": step,
            "train/loss": reduce_scalar(accelerator, mean_loss),
            "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train/batch_size": float(batch_size),
            "train/global_batch_size": float(
                batch_size * accelerator.num_processes * accumulation
            ),
            "train/gradient_accumulation_steps": float(accumulation),
        }
        wandb_payload.update(
            {
                f"train/{name}": reduce_scalar(accelerator, value)
                for name, value in mean_losses.items()
            }
        )
        should_validate = (
            step % int(_value(adaptation_cfg, "val_every_steps", 100)) == 0
            or step == max_steps
        )
        should_checkpoint = (
            step % int(_value(adaptation_cfg, "checkpoint_every_steps", 200)) == 0
            or step == max_steps
        )
        should_save_periodic = (
            periodic_checkpoint_every_steps > 0
            and step % periodic_checkpoint_every_steps == 0
        )
        if should_validate:
            if lazy_mode:
                last_metrics = _evaluate_lazy(
                    runtime,
                    target_runtime,
                    adapter,
                    eval_windows,
                    batch_size,
                    eval_generator,
                    loss_weights,
                )
            else:
                last_metrics = _evaluate(
                    runtime,
                    adapter,
                    eval_windows,
                    batch_size,
                    eval_generator,
                    loss_weights,
                )
            last_metrics = {
                name: reduce_scalar(accelerator, value)
                for name, value in last_metrics.items()
                if isinstance(value, (int, float))
            }
            last_metrics.update(
                {
                    "step": float(step),
                    "train_loss": reduce_scalar(accelerator, mean_loss),
                    **{
                        f"train_{name}": reduce_scalar(accelerator, value)
                        for name, value in mean_losses.items()
                    },
                }
            )
            wandb_payload.update(
                {
                    f"validation/{name}": float(value)
                    for name, value in last_metrics.items()
                    if isinstance(value, (int, float)) and name != "step"
                }
            )
            best_updated = last_metrics["validation_loss"] < best_val
            if best_updated:
                best_val = last_metrics["validation_loss"]
                if checkpoint_dir is not None and accelerator.is_main_process:
                    _save_checkpoint(
                        checkpoint_dir / "adapted_lam_checkpoint_best.pt",
                        runtime,
                        adapter,
                        optimizer,
                        scheduler,
                        config=config,
                        step=step,
                        best_val=best_val,
                        metrics=last_metrics,
                        source_checkpoint=source_checkpoint,
                        source_checkpoint_sha256=source_checkpoint_hash,
                        scaler=grad_scaler(accelerator),
                    )
        else:
            best_updated = False
        if should_checkpoint and checkpoint_dir is not None and accelerator.is_main_process:
            _save_checkpoint(
                checkpoint_dir / "adapted_lam_checkpoint_latest.pt",
                runtime,
                adapter,
                optimizer,
                scheduler,
                config=config,
                step=step,
                best_val=best_val,
                metrics=last_metrics,
                source_checkpoint=source_checkpoint,
                source_checkpoint_sha256=source_checkpoint_hash,
                scaler=grad_scaler(accelerator),
            )
        periodic_checkpoint_written = False
        if (
            should_save_periodic
            and checkpoint_dir is not None
            and accelerator.is_main_process
        ):
            _save_checkpoint(
                checkpoint_dir / f"adapted_lam_checkpoint_step_{step}.pt",
                runtime,
                adapter,
                optimizer,
                scheduler,
                config=config,
                step=step,
                best_val=best_val,
                metrics=last_metrics,
                source_checkpoint=source_checkpoint,
                source_checkpoint_sha256=source_checkpoint_hash,
                scaler=grad_scaler(accelerator),
            )
            periodic_checkpoint_written = True
        if wandb_run is not None:
            wandb_payload["checkpoint/best_updated"] = int(best_updated)
            wandb_payload["checkpoint/written"] = int(
                should_checkpoint and checkpoint_dir is not None
            )
            wandb_payload["checkpoint/periodic_written"] = int(
                periodic_checkpoint_written
            )
            wandb_run.log(wandb_payload, step=step)
        accelerator.wait_for_everyone()

    runtime.model.eval()
    adapter.eval()
    metrics = dict(last_metrics)
    metrics.update(
        {
            "num_train_windows": float(len(train_windows)),
            "num_eval_windows": float(len(eval_windows)),
            "action_dim": float(action_dim),
            "latent_dim": float(latent_dim),
            "trained_dynamics_module": type(fdm).__name__,
            "idm_frozen": True,
            "representation_frozen": True,
            "loss_weights": dict(loss_weights),
            "max_steps": float(max_steps),
            "batch_size": float(batch_size),
            "world_size": float(accelerator.num_processes),
            "gradient_accumulation_steps": float(accumulation),
            "global_batch_size": float(batch_size * accelerator.num_processes * accumulation),
            "adapter_init_from": str(adapter_init_from) if adapter_init_from else None,
            "lazy_loading": lazy_mode,
        }
    )
    if checkpoint_dir is not None and accelerator.is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "act_lam_action_adapter",
                "adapter_state": adapter.state_dict(),
                "model_state": adapter.state_dict(),
                "adapter": {
                    "action_dim": action_dim,
                    "latent_dim": latent_dim,
                    "hidden_dim": int(_value(adapter_cfg, "hidden_dim", 256)),
                },
                "source_checkpoint": source_checkpoint,
                "source_checkpoint_sha256": source_checkpoint_hash,
                "action_dim": action_dim,
                "latent_dim": latent_dim,
                "config": dict(config),
            },
            checkpoint_dir / "action_adapter.pt",
        )
        (checkpoint_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
        )
    if wandb_run is not None:
        wandb_run.summary.update(metrics)
        wandb_run.finish()
    accelerator.wait_for_everyone()
    return metrics


__all__ = ["run_visual_planning"]
