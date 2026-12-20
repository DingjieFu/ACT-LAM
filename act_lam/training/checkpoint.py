"""Checkpoint storage and minimal compatibility checks for ACT-LAM training."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import random
import warnings
from typing import Any

import numpy as np
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from act_lam.models.interface import capabilities, canonical_training_stage


def _plain_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping, got {type(value).__name__}")
    return dict(value)


def _scheduler_metadata(training: Any) -> dict[str, Any]:
    training_config = _plain_mapping(training)
    scheduler = _plain_mapping(training_config.get("scheduler", {}))
    optimizer = _plain_mapping(training_config.get("optimizer", {}))
    return {
        "name": str(scheduler.get("name", "constant")),
        "config": scheduler,
        "max_steps": int(training_config.get("max_steps", 0)),
        "learning_rate": float(optimizer.get("learning_rate", 0.0)),
        "optimizer_name": str(optimizer.get("name", "adamw")),
        "weight_decay": float(optimizer.get("weight_decay", 0.0)),
    }


def read_scheduler_metadata(path: Path) -> dict[str, Any]:
    """Read the saved scheduler description without loading model weights."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or not isinstance(
        checkpoint.get("scheduler"), Mapping
    ):
        raise ValueError(f"Checkpoint is missing scheduler metadata: {path}")
    return dict(checkpoint["scheduler"])


def capture_runtime_state(
    *,
    train_generator: torch.Generator | None = None,
    val_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Capture process and DataLoader RNG state for exact continuation."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    if train_generator is not None:
        state["train_generator"] = train_generator.get_state()
    if val_generator is not None:
        state["val_generator"] = val_generator.get_state()
    return state


def gather_runtime_states(
    *,
    train_generator: torch.Generator | None = None,
    val_generator: torch.Generator | None = None,
) -> list[dict[str, Any]]:
    """Gather one runtime state per process; rank zero receives the list."""

    local_state = capture_runtime_state(
        train_generator=train_generator,
        val_generator=val_generator,
    )
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return [local_state]
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    gathered: list[dict[str, Any] | None] | None = [None] * world_size if rank == 0 else None
    torch.distributed.gather_object(local_state, gathered, dst=0)
    if rank != 0:
        return []
    return [state for state in gathered if state is not None]


def _restore_runtime_state(
    checkpoint: Mapping[str, Any],
    *,
    rank: int,
    train_generator: torch.Generator | None,
    val_generator: torch.Generator | None,
) -> None:
    states = checkpoint.get("runtime_states")
    if not isinstance(states, list) or not states:
        raise ValueError("Checkpoint is missing runtime_states required for resume")
    if rank >= len(states):
        warnings.warn(
            "Checkpoint has fewer runtime states than current ranks; reusing rank 0 state.",
            RuntimeWarning,
            stacklevel=2,
        )
        state = states[0]
    else:
        state = states[rank]
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint runtime state is invalid")
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch_state = state["torch"]
        if not isinstance(torch_state, torch.Tensor):
            raise TypeError("torch RNG state must be a tensor")
        torch.set_rng_state(torch_state.detach().to(device="cpu", dtype=torch.uint8))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint runtime RNG state is invalid") from exc
    if torch.cuda.is_available() and state.get("cuda") is not None:
        cuda_state = state["cuda"]
        if not isinstance(cuda_state, torch.Tensor):
            raise TypeError("CUDA RNG state must be a tensor")
        torch.cuda.set_rng_state(cuda_state.detach().to(device="cpu", dtype=torch.uint8))
    if train_generator is not None and state.get("train_generator") is not None:
        train_state = state["train_generator"]
        if not isinstance(train_state, torch.Tensor):
            raise TypeError("train generator state must be a tensor")
        train_generator.set_state(train_state.detach().to(device="cpu", dtype=torch.uint8))
    if val_generator is not None and state.get("val_generator") is not None:
        val_state = state["val_generator"]
        if not isinstance(val_state, torch.Tensor):
            raise TypeError("validation generator state must be a tensor")
        val_generator.set_state(val_state.detach().to(device="cpu", dtype=torch.uint8))


def _require_checkpoint(checkpoint: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a mapping")
    missing = [field for field in fields if field not in checkpoint]
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {', '.join(missing)}")
    return checkpoint


def _validate_model_and_representation(
    checkpoint: Mapping[str, Any],
    *,
    model_config: Any,
    representation_metadata: Mapping[str, Any],
) -> None:
    model_block = checkpoint.get("model")
    if not isinstance(model_block, Mapping):
        raise ValueError("Checkpoint is missing model metadata")
    expected_model = _plain_mapping(model_config)
    saved_name = str(model_block.get("name", ""))
    expected_name = str(expected_model.get("name", ""))
    if saved_name != expected_name:
        raise ValueError(
            f"Checkpoint model.name={saved_name!r} does not match "
            f"current model.name={expected_name!r}"
        )

    saved_representation = checkpoint.get("representation")
    if not isinstance(saved_representation, Mapping):
        raise ValueError("Checkpoint is missing representation metadata")
    if saved_representation.get("mode") != representation_metadata.get("mode"):
        raise ValueError(
            "Checkpoint representation.mode does not match the current representation"
        )
    try:
        saved_channels = int(saved_representation["state_channels"])
        expected_channels = int(representation_metadata["state_channels"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid representation.state_channels metadata") from exc
    if saved_channels != expected_channels:
        raise ValueError(
            f"Checkpoint state_channels={saved_channels} does not match "
            f"current value {expected_channels}"
        )

    saved_shape = saved_representation.get("state_shape")
    expected_shape = representation_metadata.get("state_shape")
    if saved_shape is not None and expected_shape is not None:
        saved_shape = tuple(int(value) for value in saved_shape)
        expected_shape = tuple(int(value) for value in expected_shape)
        if saved_shape != expected_shape:
            raise ValueError(
                f"Checkpoint state_shape={saved_shape!r} does not match "
                f"current value {expected_shape!r}"
            )


def _warn_resume_differences(
    checkpoint: Mapping[str, Any],
    *,
    scheduler_metadata: Mapping[str, Any],
    world_size: int,
) -> None:
    saved_scheduler = checkpoint.get("scheduler")
    if isinstance(saved_scheduler, Mapping) and dict(saved_scheduler) != dict(scheduler_metadata):
        warnings.warn(
            "Resume checkpoint scheduler/optimizer metadata differs from the current "
            "configuration; restored checkpoint state will be used.",
            RuntimeWarning,
            stacklevel=2,
        )
    saved_world_size = int(checkpoint.get("world_size", world_size))
    if saved_world_size != int(world_size):
        warnings.warn(
            f"Resume checkpoint used world_size={saved_world_size}, current world_size={world_size}; continuing.",
            RuntimeWarning,
            stacklevel=2,
        )


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any | None,
    step: int,
    epoch: int,
    batch_in_epoch: int,
    best_val: float,
    config: DictConfig,
    representation_metadata: Mapping[str, Any],
    world_size: int,
    runtime_states: list[dict[str, Any]],
    scheduler_metadata: Mapping[str, Any] | None = None,
) -> None:
    training = config.training
    model_cfg = OmegaConf.to_container(config.model, resolve=True)
    if not isinstance(model_cfg, dict):
        raise TypeError("config.model must be a mapping")
    model_name = str(model_cfg.get("name", "unknown"))
    stage_name = canonical_training_stage(str(training.get("stage", "teacher_forcing")))
    payload = {
        "model": {
            "name": model_name,
            "config": model_cfg,
            "capabilities": capabilities(model),
        },
        "representation": dict(representation_metadata),
        "stage": {
            "name": stage_name,
            "objective": str(config.get("task", stage_name)),
            "step": int(step),
            "max_steps": int(training.get("max_steps", 0)),
            "selection_metric": str(training.get("selection_metric", "loss")),
        },
        "scheduler": dict(
            scheduler_metadata
            if scheduler_metadata is not None
            else _scheduler_metadata(training)
        ),
        "parent_checkpoint": (
            None
            if training.get("init_from") in (None, "")
            else str(training.get("init_from"))
        ),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else {},
        "runtime_states": runtime_states,
        "epoch": int(epoch),
        "batch_in_epoch": int(batch_in_epoch),
        "best_val": float(best_val),
        "world_size": int(world_size),
        "config": OmegaConf.to_container(config, resolve=True),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model_initialization(
    path: Path,
    model: torch.nn.Module,
    device: torch.device,
    *,
    model_config: Any,
    representation_metadata: Mapping[str, Any],
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Initialization checkpoint does not exist: {path}")
    checkpoint = _require_checkpoint(
        torch.load(path, map_location=device, weights_only=False),
        ("model", "representation", "model_state", "config"),
    )
    _validate_model_and_representation(
        checkpoint,
        model_config=model_config,
        representation_metadata=representation_metadata,
    )
    model.load_state_dict(checkpoint["model_state"])


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any | None,
    device: torch.device,
    world_size: int,
    *,
    model_config: Any,
    representation_metadata: Mapping[str, Any],
    scheduler_metadata: Mapping[str, Any],
    current_stage: str | None = None,
    rank: int,
    train_generator: torch.Generator | None,
    val_generator: torch.Generator | None,
) -> tuple[int, int, int, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    checkpoint = _require_checkpoint(
        torch.load(path, map_location=device, weights_only=False),
        (
            "model",
            "representation",
            "model_state",
            "optimizer_state",
            "scheduler_state",
            "scaler_state",
            "runtime_states",
            "stage",
            "config",
        ),
    )
    _validate_model_and_representation(
        checkpoint,
        model_config=model_config,
        representation_metadata=representation_metadata,
    )
    saved_stage = checkpoint.get("stage")
    if not isinstance(saved_stage, Mapping):
        raise ValueError("Checkpoint stage metadata is invalid")
    if current_stage is not None:
        expected_stage = canonical_training_stage(current_stage)
        actual_stage = canonical_training_stage(str(saved_stage.get("name", "")))
        if actual_stage != expected_stage:
            raise ValueError(
                "Resume checkpoint stage does not match the current training stage: "
                f"checkpoint={actual_stage!r}, current={expected_stage!r}. "
                "Use training.init_from to start a new stage from the old weights."
            )
    _warn_resume_differences(
        checkpoint,
        scheduler_metadata=scheduler_metadata,
        world_size=world_size,
    )
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    if scaler is not None and checkpoint["scaler_state"]:
        scaler.load_state_dict(checkpoint["scaler_state"])
    _restore_runtime_state(
        checkpoint,
        rank=rank,
        train_generator=train_generator,
        val_generator=val_generator,
    )
    return (
        int(saved_stage.get("step", 0)),
        int(checkpoint.get("epoch", 0)),
        int(checkpoint.get("batch_in_epoch", 0)),
        float(checkpoint.get("best_val", float("inf"))),
    )


def resolve_checkpoint_path(value: str | Path) -> Path:
    return Path(to_absolute_path(str(value))).expanduser()
