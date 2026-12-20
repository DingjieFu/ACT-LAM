"""Frozen-LAM continuous-action linear probing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .datasets import LazyTrajectory, Trajectory
from .feature_extractor import (
    build_window_refs,
    extract_action_windows,
    load_window_batch,
    windows_to_pairs,
)
from .runtime import (
    DownstreamRuntime,
    cache_fingerprint,
    load_cache,
    make_grad_scaler,
    save_cache,
)


class LinearActionProbe(nn.Module):
    """A capacity-matched linear map from latent action to raw action."""

    def __init__(self, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(int(latent_dim), int(action_dim))

    def forward(self, latent_actions: torch.Tensor) -> torch.Tensor:
        return self.linear(latent_actions)


def _value(config: Mapping[str, Any], name: str, default: Any) -> Any:
    value = config.get(name, default)
    return default if value is None else value


def _normalization(actions: torch.Tensor, enabled: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not enabled:
        return torch.zeros(actions.shape[1]), torch.ones(actions.shape[1])
    mean = actions.mean(dim=0)
    std = actions.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def _metrics(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    error = predicted - target
    mse = error.square().mean()
    mae = error.abs().mean()
    target_centered = target - target.mean(dim=0, keepdim=True)
    ss_tot = target_centered.square().sum().clamp_min(1e-12)
    r2 = 1.0 - error.square().sum() / ss_tot
    result = {
        "mse": float(mse),
        "mae": float(mae),
        "r2": float(r2),
        "num_pairs": float(target.shape[0]),
    }
    for index, value in enumerate(error.square().mean(dim=0)):
        result[f"mse_dim_{index}"] = float(value)
    return result


def _extract_lazy_pairs(
    runtime: DownstreamRuntime,
    trajectories: Sequence[LazyTrajectory],
    *,
    seq_len: int,
    stride: int,
    max_windows: int | None,
    max_pairs: int | None,
    extraction_batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Extract a bounded pair set without materializing full trajectories.

    Linear Probe only needs a small flattened pair set. Build lightweight
    window references first, then decode and encode one window batch at a
    time. The cap is applied before appending tensors, so image memory is
    bounded by the extraction batch rather than the dataset size.
    """

    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if extraction_batch_size <= 0:
        raise ValueError("extraction_batch_size must be positive")
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError("max_pairs must be positive when provided")
    if max_windows is not None and max_windows <= 0:
        raise ValueError("max_windows must be positive when provided")

    # Avoid indexing every trajectory when the pair cap can be reached with
    # a small prefix of strided windows.
    window_limit = max_windows
    if max_pairs is not None:
        pair_window_limit = max(1, math.ceil(max_pairs / (seq_len - 1)))
        window_limit = (
            pair_window_limit
            if window_limit is None
            else min(window_limit, pair_window_limit)
        )
    refs = build_window_refs(
        trajectories,
        seq_len=seq_len,
        stride=stride,
        mode="strided",
        windows_per_trajectory=1,
        seed=seed,
        max_windows=window_limit,
    )
    if not refs:
        raise ValueError("No usable lazy windows were available for Linear Probe")

    features: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    groups: list[str] = []
    pair_count = 0
    for offset in range(0, len(refs), extraction_batch_size):
        batch_refs = refs[offset : offset + extraction_batch_size]
        _, raw_actions, latent_actions = load_window_batch(runtime, batch_refs)
        batch_latent = latent_actions.reshape(-1, latent_actions.shape[-1]).float().cpu()
        batch_actions = raw_actions.reshape(-1, raw_actions.shape[-1]).float().cpu()
        take = batch_latent.shape[0]
        if max_pairs is not None:
            take = min(take, max_pairs - pair_count)
        if take <= 0:
            break
        features.append(batch_latent[:take])
        actions.append(batch_actions[:take])
        for ref in batch_refs:
            for transition in range(seq_len - 1):
                if len(groups) >= pair_count + take:
                    break
                groups.append(f"{ref.group_id}:{transition}")
        pair_count += take
        if max_pairs is not None and pair_count >= max_pairs:
            break
    if not features:
        raise ValueError("No transition pairs were available for Linear Probe")
    return torch.cat(features, dim=0), torch.cat(actions, dim=0), groups[:pair_count]


def run_linear_probe(
    runtime: DownstreamRuntime,
    train_trajectories: Sequence[Trajectory | LazyTrajectory],
    eval_trajectories: Sequence[Trajectory | LazyTrajectory],
    config: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit/evaluate a raw-action probe using one trajectory split at a time."""

    seq_len = int(_value(config, "seq_len", 16))
    stride = int(_value(config, "stride", seq_len))

    def extract_or_load(
        trajectories: Sequence[Trajectory | LazyTrajectory],
        split: str,
        max_windows: int | None,
        max_pairs: int | None,
        seed_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        cache_value = _value(config, "cache_dir", None)
        cache_path = None
        metadata = {
            "checkpoint": str(runtime.checkpoint),
            "split": split,
            "trajectory_ids": [trajectory.trajectory_id for trajectory in trajectories],
            "seq_len": seq_len,
            "stride": stride,
            "max_windows": max_windows,
            "max_pairs": max_pairs,
            "data_root": _value(config, "data_root", None),
            "load_mode": _value(config, "load_mode", "eager"),
        }
        if cache_value:
            fingerprint = cache_fingerprint(metadata)
            cache_path = (
                Path(str(cache_value)).expanduser()
                / f"linear_probe_{split}_{fingerprint}.pt"
            )
            cached = load_cache(cache_path, metadata=metadata)
            if cached is not None:
                return cached
        if trajectories and isinstance(trajectories[0], LazyTrajectory):
            if not all(isinstance(item, LazyTrajectory) for item in trajectories):
                raise TypeError("Linear Probe cannot mix lazy and eager trajectories")
            pairs = _extract_lazy_pairs(
                runtime,
                trajectories,
                seq_len=seq_len,
                stride=stride,
                max_windows=max_windows,
                max_pairs=max_pairs,
                extraction_batch_size=int(_value(config, "extraction_batch_size", 1)),
                seed=int(_value(config, "seed", 42)) + seed_offset,
            )
        else:
            if not all(isinstance(item, Trajectory) for item in trajectories):
                raise TypeError("Linear Probe cannot mix lazy and eager trajectories")
            windows = extract_action_windows(
                runtime,
                trajectories,
                seq_len=seq_len,
                stride=stride,
                max_windows=max_windows,
            )
            pairs = windows_to_pairs(windows, max_pairs=max_pairs)
        if cache_path is not None:
            save_cache(
                cache_path,
                metadata=metadata,
                features=pairs[0],
                actions=pairs[1],
                groups=pairs[2],
            )
        return pairs

    train_features, train_actions, _ = extract_or_load(
        train_trajectories,
        "train",
        _value(config, "max_train_windows", None),
        None if _value(config, "max_train_pairs", 800) is None else int(_value(config, "max_train_pairs", 800)),
        0,
    )
    eval_features, eval_actions, _ = extract_or_load(
        eval_trajectories,
        "eval",
        _value(config, "max_eval_windows", None),
        None if _value(config, "max_eval_pairs", 200) is None else int(_value(config, "max_eval_pairs", 200)),
        1,
    )
    target_mean, target_std = _normalization(
        train_actions, bool(_value(config, "normalize_target", False))
    )
    train_target = (train_actions - target_mean) / target_std

    latent_dim = int(train_features.shape[-1])
    action_dim = int(train_actions.shape[-1])
    model = LinearActionProbe(latent_dim, action_dim).to(runtime.device)
    optimizer_name = str(_value(config, "optimizer", "sgd")).lower()
    if optimizer_name != "sgd":
        raise ValueError("LinearActionProbe currently supports optimizer=sgd only")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=float(_value(config, "learning_rate", 0.01))
    )
    loader = DataLoader(
        TensorDataset(train_features, train_target),
        batch_size=int(_value(config, "batch_size", 32)),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(_value(config, "seed", 42))),
    )
    scaler = make_grad_scaler(runtime)
    model.train()
    epochs = int(_value(config, "epochs", 5000))
    for _ in range(epochs):
        for features, target in loader:
            features = features.to(runtime.device)
            target = target.to(runtime.device)
            optimizer.zero_grad(set_to_none=True)
            with runtime.autocast():
                loss = nn.functional.mse_loss(model(features), target)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

    model.eval()
    with torch.inference_mode(), runtime.autocast():
        prediction = model(eval_features.to(runtime.device)).float().cpu()
    prediction = prediction * target_std + target_mean
    metrics = _metrics(prediction, eval_actions)
    metrics.update(
        {
            "train_pairs": float(train_features.shape[0]),
            "latent_dim": float(latent_dim),
            "action_dim": float(action_dim),
        }
    )
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "latent_dim": latent_dim,
                "action_dim": action_dim,
                "target_mean": target_mean,
                "target_std": target_std,
                "config": dict(config),
            },
            destination / "probe_checkpoint.pt",
        )
        (destination / "metrics.json").write_text(
            __import__("json").dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
    return metrics


__all__ = ["LinearActionProbe", "run_linear_probe"]
