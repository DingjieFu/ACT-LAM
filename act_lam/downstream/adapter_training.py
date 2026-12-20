"""Generic raw-action to latent-action adapter initialization.

This follows the ``fast_init_mlp.py`` warm-up protocol of DiLA.  It deliberately
depends only on the downstream LAM contract (``get_latent_actions``), so the
model internals are not touched during the warm-up.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from accelerate import Accelerator
from torch import nn

from act_lam.training.optimizers import build_optimizer

from .adapters import ActionMLP
from .datasets import LazyTrajectory, Trajectory
from .feature_extractor import (
    WindowRef,
    build_window_refs,
    load_window_batch,
    resolve_window_config,
)
from .runtime import DownstreamRuntime
from .distributed import grad_scaler, make_accelerator, reduce_scalar, shard_items


ACTION_ADAPTER_WARMUP_EPOCHS = 3000


def checkpoint_sha256(path: str | Path | None) -> str | None:
    """Return a checkpoint content hash for provenance metadata.

    The hash is informational only. Loaders intentionally do not require it,
    so checkpoints written before this metadata was introduced remain usable.
    """

    if path is None:
        return None
    checkpoint = Path(path).expanduser()
    if not checkpoint.is_file():
        return None
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _value(config: Mapping[str, Any], name: str, default: Any) -> Any:
    value = config.get(name, default)
    return default if value is None else value


def _scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    name = str(name).lower()
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    if name != "cosine":
        raise ValueError("scheduler.name must be one of: constant, cosine")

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


def _batches(
    actions: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
    *,
    shuffle: bool,
):
    if actions.shape[0] == 0:
        return
    order = (
        torch.randperm(actions.shape[0], generator=generator)
        if shuffle
        else torch.arange(actions.shape[0])
    )
    for begin in range(0, actions.shape[0], batch_size):
        indices = order[begin : begin + batch_size]
        yield actions[indices], targets[indices]


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _save_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(dict(value), indent=2, default=str) + "\n", encoding="utf-8")


def _save_checkpoint(
    path: Path,
    adapter: ActionMLP,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    runtime: DownstreamRuntime,
    config: Mapping[str, Any],
    step: int,
    best_val: float,
    metrics: Mapping[str, Any],
    scaler: Any | None,
    generator_state: Any,
    source_checkpoint_sha256: str | None,
) -> None:
    payload = {
        "format": "act_lam_action_adapter",
        "adapter_state": adapter.state_dict(),
        "adapter": {
            "action_dim": adapter.action_dim,
            "latent_dim": adapter.latent_dim,
            "hidden_dim": int(config["hidden_dim"]),
        },
        "source_checkpoint": str(runtime.checkpoint),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_model": runtime.payload.get("model", {}),
        "epoch": int(step),
        "step": int(step),
        "best_val": float(best_val),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else {},
        "runtime_state": _rng_state(),
        "generator_state": generator_state,
        "config": dict(config),
        "metrics": dict(metrics),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _restore_rng_state(state: Any) -> None:
    """Restore process RNGs saved by a warm-up checkpoint when available."""

    if not isinstance(state, Mapping):
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def _restore_warmup_checkpoint(
    adapter: ActionMLP,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    accelerator: Accelerator,
    checkpoint: str | Path,
    generator: torch.Generator,
    *,
    map_location: str | torch.device,
) -> tuple[int, float, dict[str, Any]]:
    """Restore all state needed to continue the epoch-based warm-up."""

    payload = load_adapter_checkpoint(
        accelerator.unwrap_model(adapter), checkpoint, map_location=map_location
    )
    if not isinstance(payload.get("optimizer_state"), Mapping):
        raise ValueError(
            "Warm-up resume requires adapter_checkpoint_latest.pt/best.pt with "
            "optimizer_state; use adapter.init_from for a weights-only checkpoint"
        )
    if not isinstance(payload.get("scheduler_state"), Mapping):
        raise ValueError(
            "Warm-up resume checkpoint has no scheduler_state; use adapter.init_from "
            "for a weights-only checkpoint"
        )
    generator_state = payload.get("generator_state")
    if isinstance(generator_state, (list, tuple)):
        index = int(accelerator.process_index)
        if index >= len(generator_state):
            raise ValueError(
                "Warm-up resume checkpoint has generator states for fewer ranks "
                f"({len(generator_state)}) than the current process index ({index})"
            )
        generator_state = generator_state[index]
    if not isinstance(generator_state, torch.Tensor):
        raise ValueError(
            "Warm-up resume checkpoint has no generator_state; it predates exact "
            "resume support, so use adapter.init_from instead"
        )
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    scaler_state = payload.get("scaler_state")
    scaler = grad_scaler(accelerator)
    if scaler is not None and isinstance(scaler_state, Mapping) and scaler_state:
        scaler.load_state_dict(scaler_state)
    _restore_rng_state(payload.get("runtime_state"))
    generator.set_state(generator_state)
    epoch = int(payload.get("epoch", payload.get("step", 0)))
    if epoch < 0:
        raise ValueError(f"Warm-up resume checkpoint has invalid epoch={epoch}")
    metrics = payload.get("metrics", {})
    return epoch, float(payload.get("best_val", float("inf"))), dict(metrics) if isinstance(metrics, Mapping) else {}


def _generator_state_for_checkpoint(
    accelerator: Accelerator, generator: torch.Generator
) -> Any:
    """Collect one shuffle-generator state per process for multi-GPU resume."""

    state = generator.get_state()
    if accelerator.num_processes == 1:
        return state
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("Accelerate reports multiple processes but torch.distributed is unavailable")
    states: list[Any] = [None] * int(accelerator.num_processes)
    torch.distributed.all_gather_object(states, state)
    return states


def load_adapter_checkpoint(
    adapter: ActionMLP,
    checkpoint: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> Mapping[str, Any]:
    """Load a warm-up checkpoint into an existing generic adapter.

    ``action_adapter.pt`` files written by the previous Visual Planning
    runner are also accepted through their legacy ``model_state`` key.
    """

    payload = torch.load(Path(checkpoint).expanduser(), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid adapter checkpoint: {checkpoint}")
    state = payload.get("adapter_state", payload.get("model_state"))
    if not isinstance(state, Mapping):
        raise ValueError(f"Adapter checkpoint has no adapter_state: {checkpoint}")
    metadata = payload.get("adapter", {})
    if isinstance(metadata, Mapping):
        for name, expected in (
            ("action_dim", adapter.action_dim),
            ("latent_dim", adapter.latent_dim),
            ("hidden_dim", adapter.hidden_dim),
        ):
            stored = metadata.get(name)
            if stored is not None and int(stored) != int(expected):
                raise ValueError(
                    f"Adapter checkpoint {checkpoint} has {name}={stored}, expected {expected}"
                )
    adapter.load_state_dict(state, strict=True)
    return payload


@torch.no_grad()
def _evaluate(
    adapter: ActionMLP,
    actions: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> float:
    adapter.eval()
    losses: list[torch.Tensor] = []
    for action_batch, target_batch in _batches(
        actions, targets, batch_size, generator, shuffle=False
    ):
        predicted = adapter(action_batch.to(device, non_blocking=True))
        losses.append(nn.functional.mse_loss(predicted, target_batch.to(device)).float().cpu())
    if not losses:
        raise ValueError("No adapter validation pairs are available")
    return float(torch.stack(losses).mean())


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


def _limit_refs_to_pairs(
    refs: Sequence[WindowRef], max_pairs: int | None
) -> list[WindowRef]:
    """Bound lazy window metadata before any RGB or latent extraction."""

    values = list(refs)
    if max_pairs is None:
        return values
    limit = int(max_pairs)
    if limit <= 0:
        raise ValueError("data.max_*_pairs must be positive when provided")
    selected: list[WindowRef] = []
    pair_count = 0
    for ref in values:
        selected.append(ref)
        pair_count += ref.seq_len - 1
        if pair_count >= limit:
            break
    return selected


@torch.no_grad()
def _evaluate_lazy(
    runtime: DownstreamRuntime,
    adapter: ActionMLP,
    refs: Sequence[WindowRef],
    batch_size: int,
    generator: torch.Generator,
) -> float:
    adapter.eval()
    losses: list[torch.Tensor] = []
    for selected in _ref_batches(refs, batch_size, generator, shuffle=False):
        _states, actions, targets = load_window_batch(runtime, selected)
        predicted = adapter(actions)
        losses.append(torch.nn.functional.mse_loss(predicted, targets).float().cpu())
    if not losses:
        raise ValueError("No adapter validation windows are available")
    return float(torch.stack(losses).mean())


def _extract_lazy_pairs(
    runtime: DownstreamRuntime,
    refs: Sequence[WindowRef],
    *,
    extraction_batch_size: int,
    max_pairs: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract a compact CPU action-pair dataset from lazy windows once.

    DiLA's fast initialization trains on flattened action/time pairs for many
    epochs.  Keeping only raw actions and posterior targets on CPU preserves
    the lazy RGB behavior while avoiding an expensive LAM forward on every
    MLP update.
    """

    if extraction_batch_size <= 0:
        raise ValueError("data.extraction_batch_size must be positive")
    if max_pairs is not None and int(max_pairs) <= 0:
        raise ValueError("data.max_*_pairs must be positive when provided")
    action_batches: list[torch.Tensor] = []
    target_batches: list[torch.Tensor] = []
    pair_count = 0
    extraction_generator = torch.Generator().manual_seed(0)
    for selected in _ref_batches(
        refs, extraction_batch_size, extraction_generator, shuffle=False
    ):
        _states, actions, targets = load_window_batch(runtime, selected)
        actions = actions.detach().cpu().reshape(-1, actions.shape[-1])
        targets = targets.detach().cpu().reshape(-1, targets.shape[-1])
        take = actions.shape[0]
        if max_pairs is not None:
            take = min(take, int(max_pairs) - pair_count)
        if take <= 0:
            break
        action_batches.append(actions[:take])
        target_batches.append(targets[:take])
        pair_count += take
        if max_pairs is not None and pair_count >= int(max_pairs):
            break
    if not action_batches:
        raise ValueError("No lazy action pairs were extracted")
    return torch.cat(action_batches), torch.cat(target_batches)


def _fit_action_adapter_lazy_epochs(
    runtime: DownstreamRuntime,
    train_trajectories: Sequence[LazyTrajectory],
    eval_trajectories: Sequence[LazyTrajectory],
    config: Mapping[str, Any],
    *,
    output_dir: str | Path,
    accelerator: Accelerator,
) -> dict[str, Any]:
    """Match DiLA/AdaWorld fast_init_mlp: flattened pairs over epochs."""

    data_cfg = config.get("data", {})
    if not isinstance(data_cfg, Mapping):
        data_cfg = {}
    window_cfg = resolve_window_config(
        config, "warmup", default_mode="full", default_length=None
    )
    train_refs = build_window_refs(
        train_trajectories,
        seq_len=window_cfg["length"],
        stride=window_cfg["stride"],
        mode=window_cfg["mode"],
        windows_per_trajectory=window_cfg["windows_per_trajectory"],
        seed=int(_value(config, "seed", 42)),
        max_windows=window_cfg["max_train_windows"],
    )
    eval_refs = build_window_refs(
        eval_trajectories,
        seq_len=window_cfg["length"],
        stride=window_cfg["stride"],
        mode=window_cfg["mode"],
        windows_per_trajectory=window_cfg["windows_per_trajectory"],
        seed=int(_value(config, "seed", 42)) + 1,
        max_windows=window_cfg["max_eval_windows"],
    )
    if not train_refs or not eval_refs:
        raise ValueError("No lazy windows are available for adapter training")
    train_refs = _limit_refs_to_pairs(
        train_refs, _value(data_cfg, "max_train_pairs", None)
    )
    eval_refs = _limit_refs_to_pairs(
        eval_refs, _value(data_cfg, "max_eval_pairs", None)
    )
    train_refs = shard_items(train_refs, accelerator)
    eval_refs = shard_items(eval_refs, accelerator)

    extraction_batch_size = int(_value(data_cfg, "extraction_batch_size", 1))
    train_actions, train_targets = _extract_lazy_pairs(
        runtime,
        train_refs,
        extraction_batch_size=extraction_batch_size,
        max_pairs=_value(data_cfg, "max_train_pairs", None),
    )
    eval_actions, eval_targets = _extract_lazy_pairs(
        runtime,
        eval_refs,
        extraction_batch_size=extraction_batch_size,
        max_pairs=_value(data_cfg, "max_eval_pairs", None),
    )

    adapter_cfg = config.get("adapter", {})
    if not isinstance(adapter_cfg, Mapping):
        adapter_cfg = {}
    hidden_dim = int(_value(adapter_cfg, "hidden_dim", 256))
    runtime.representation.requires_grad_(False)
    runtime.model.requires_grad_(False)
    runtime.representation.eval()
    runtime.model.eval()
    adapter = ActionMLP(
        int(train_actions.shape[-1]), int(train_targets.shape[-1]), hidden_dim=hidden_dim
    ).to(runtime.device)
    adapter_init_from = _value(adapter_cfg, "init_from", None)
    if adapter_init_from:
        load_adapter_checkpoint(adapter, adapter_init_from, map_location=runtime.device)

    training_cfg = config.get("adaptation", config.get("training", {}))
    if not isinstance(training_cfg, Mapping):
        training_cfg = {}
    epochs = int(_value(training_cfg, "epochs", ACTION_ADAPTER_WARMUP_EPOCHS))
    batch_size = int(_value(training_cfg, "batch_size", 10))
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("adapter epochs and batch_size must be positive")
    optimizer_cfg = training_cfg.get("optimizer", {})
    if not isinstance(optimizer_cfg, Mapping):
        optimizer_cfg = {}
    optimizer = build_optimizer(adapter.parameters(), optimizer_cfg)
    adapter, optimizer = accelerator.prepare(adapter, optimizer)
    scheduler_cfg = training_cfg.get("scheduler", {})
    if not isinstance(scheduler_cfg, Mapping):
        scheduler_cfg = {}
    scheduler = _scheduler(
        optimizer,
        str(_value(scheduler_cfg, "name", "constant")),
        int(_value(scheduler_cfg, "warmup_steps", 0)),
        epochs,
    )
    seed = int(_value(config, "seed", 42))
    generator = torch.Generator().manual_seed(seed)
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    resume_from = _value(training_cfg, "resume_from", None)
    start_epoch = 1
    best_val = float("inf")
    last_metrics: dict[str, Any] = {}
    if resume_from:
        completed_epoch, best_val, last_metrics = _restore_warmup_checkpoint(
            adapter,
            optimizer,
            scheduler,
            accelerator,
            resume_from,
            generator,
            map_location=runtime.device,
        )
        if completed_epoch > epochs:
            raise ValueError(
                f"Warm-up checkpoint is at epoch {completed_epoch}, beyond configured "
                f"target {epochs}"
            )
        start_epoch = completed_epoch + 1
        last_metrics = {
            **last_metrics,
            "resumed_from": str(Path(resume_from).expanduser().resolve()),
        }
    checkpoint_config = {
        "hidden_dim": hidden_dim,
        "data": dict(data_cfg),
        "warmup_window": dict(window_cfg),
        "adaptation": dict(training_cfg),
        "seed": seed,
        "training_semantics": "dila_fast_init_mlp_epochs",
    }
    source_checkpoint_hash = checkpoint_sha256(runtime.checkpoint)
    wandb_cfg = config.get("wandb", {})
    if not isinstance(wandb_cfg, Mapping):
        wandb_cfg = {}
    wandb_run = None
    if accelerator.is_main_process and bool(_value(wandb_cfg, "enabled", False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "W&B logging is enabled but wandb is not installed in the lam environment"
            ) from exc
        run_name = _value(wandb_cfg, "run_name", None) or f"action_adapter_warmup-{output.name}"
        wandb_run = wandb.init(
            project=str(_value(wandb_cfg, "project", "ACT-LAM")),
            name=str(run_name),
            config=checkpoint_config,
            dir=str(output),
        )
    for epoch in range(start_epoch, epochs + 1):
        adapter.train()
        epoch_losses: list[torch.Tensor] = []
        for actions, targets in _batches(
            train_actions, train_targets, batch_size, generator, shuffle=True
        ):
            optimizer.zero_grad(set_to_none=True)
            actions = actions.to(runtime.device, non_blocking=True)
            targets = targets.to(runtime.device, non_blocking=True)
            with runtime.autocast():
                loss = torch.nn.functional.mse_loss(adapter(actions), targets)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(loss.detach().float().cpu())

        train_loss = reduce_scalar(accelerator, torch.stack(epoch_losses).mean())
        epoch_log = {
            "epoch": epoch,
            "train/adapter_mse": train_loss,
            "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train/num_pairs": float(train_actions.shape[0]),
        }
        val_every = int(_value(training_cfg, "val_every_epochs", 100))
        checkpoint_every = int(_value(training_cfg, "checkpoint_every_epochs", 100))
        should_validate = epoch % val_every == 0 or epoch == epochs
        should_checkpoint = epoch % checkpoint_every == 0 or epoch == epochs
        if should_validate:
            val_loss = _evaluate(
                adapter,
                eval_actions,
                eval_targets,
                batch_size,
                runtime.device,
                torch.Generator().manual_seed(seed + epoch),
            )
            val_loss = reduce_scalar(accelerator, val_loss)
            epoch_log["validation/adapter_mse"] = val_loss
            last_metrics = {
                "epoch": float(epoch),
                "train_adapter_mse": train_loss,
                "validation_adapter_mse": val_loss,
                "num_train_pairs": float(train_actions.shape[0]),
                "num_eval_pairs": float(eval_actions.shape[0]),
                "num_train_trajectories": float(len(train_trajectories)),
                "num_eval_trajectories": float(len(eval_trajectories)),
                "lazy_loading": True,
                "training_semantics": "dila_fast_init_mlp_epochs",
            }
            if val_loss < best_val:
                best_val = val_loss
                generator_state = _generator_state_for_checkpoint(accelerator, generator)
                if accelerator.is_main_process:
                    _save_checkpoint(
                        output / "adapter_checkpoint_best.pt",
                        accelerator.unwrap_model(adapter),
                        optimizer,
                        scheduler,
                        runtime=runtime,
                        config=checkpoint_config,
                        step=epoch,
                        best_val=best_val,
                        metrics=last_metrics,
                        scaler=grad_scaler(accelerator),
                        generator_state=generator_state,
                        source_checkpoint_sha256=source_checkpoint_hash,
                    )
        if wandb_run is not None:
            wandb_run.log(epoch_log, step=epoch)
        if should_checkpoint:
            generator_state = _generator_state_for_checkpoint(accelerator, generator)
            if accelerator.is_main_process:
                _save_checkpoint(
                    output / "adapter_checkpoint_latest.pt",
                    accelerator.unwrap_model(adapter),
                    optimizer,
                    scheduler,
                    runtime=runtime,
                    config=checkpoint_config,
                    step=epoch,
                    best_val=best_val,
                    metrics=last_metrics,
                    scaler=grad_scaler(accelerator),
                    generator_state=generator_state,
                    source_checkpoint_sha256=source_checkpoint_hash,
                )
        accelerator.wait_for_everyone()

    saved_adapter = accelerator.unwrap_model(adapter)
    adapter_payload = {
        "format": "act_lam_action_adapter",
        "adapter_state": saved_adapter.state_dict(),
        "adapter": {
            "action_dim": saved_adapter.action_dim,
            "latent_dim": saved_adapter.latent_dim,
            "hidden_dim": hidden_dim,
        },
        "source_checkpoint": str(runtime.checkpoint),
        "source_checkpoint_sha256": source_checkpoint_hash,
        "metrics": last_metrics,
    }
    if accelerator.is_main_process:
        torch.save(adapter_payload, output / "action_adapter.pt")
    accelerator.wait_for_everyone()
    last_metrics.update(
        {
            "action_dim": float(saved_adapter.action_dim),
            "latent_dim": float(saved_adapter.latent_dim),
            "hidden_dim": float(hidden_dim),
            "epochs": float(epochs),
        }
    )
    if accelerator.is_main_process:
        _save_json(output / "metrics.json", last_metrics)
        if wandb_run is not None:
            wandb_run.finish()
    return last_metrics


def fit_action_adapter(
    runtime: DownstreamRuntime,
    train_trajectories: Sequence[Trajectory],
    eval_trajectories: Sequence[Trajectory],
    config: Mapping[str, Any],
    *,
    output_dir: str | Path,
    accelerator: Accelerator | None = None,
) -> dict[str, Any]:
    """Fit a raw-action adapter against frozen LAM posterior actions."""

    if accelerator is None:
        accelerator = make_accelerator(runtime.precision, str(runtime.device))

    if train_trajectories and isinstance(train_trajectories[0], LazyTrajectory):
        if not all(isinstance(item, LazyTrajectory) for item in train_trajectories):
            raise TypeError("Lazy adapter training requires lazy train trajectories")
        if not all(isinstance(item, LazyTrajectory) for item in eval_trajectories):
            raise TypeError("Lazy adapter training requires lazy validation trajectories")
        return _fit_action_adapter_lazy_epochs(
            runtime,
            train_trajectories,
            eval_trajectories,
            config,
            output_dir=output_dir,
            accelerator=accelerator,
        )

    raise TypeError(
        "ActionMLP warm-up uses flattened-pair epochs and requires "
        "LazyTrajectory inputs from load_lazy_trajectories"
    )



__all__ = [
    "ACTION_ADAPTER_WARMUP_EPOCHS",
    "checkpoint_sha256",
    "fit_action_adapter",
    "load_adapter_checkpoint",
]
