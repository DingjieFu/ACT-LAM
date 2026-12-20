"""Windowed latent-action extraction for downstream tasks.

The extractor deliberately works on complete downstream trajectories.  This
keeps trajectory boundaries visible and prevents a random window split from
leaking adjacent frames between train and test.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import torch

from .datasets import LazyTrajectory, Trajectory
from .runtime import (
    DownstreamRuntime,
    extract_latent_actions,
    extract_latent_actions_batch,
)


@dataclass(frozen=True)
class EncodedActionWindow:
    """One encoded context window and its aligned raw/latent transitions."""

    group_id: str
    trajectory_id: str
    start: int
    states: torch.Tensor  # [T,C,H,W]
    latent_actions: torch.Tensor  # [T-1,D]
    actions: torch.Tensor  # [T-1,A]


@dataclass(frozen=True)
class WindowRef:
    """A small reference to a window; image tensors are loaded on demand."""

    trajectory: LazyTrajectory
    start: int
    seq_len: int

    @property
    def group_id(self) -> str:
        return f"{self.trajectory.trajectory_id}:{self.start}"


def resolve_window_config(
    config: Mapping[str, Any],
    stage: str,
    *,
    default_mode: str,
    default_length: int | None,
) -> dict[str, Any]:
    """Resolve stage-specific window settings without changing old configs."""

    data = config.get("data", {})
    if not isinstance(data, Mapping):
        data = {}
    stage_config = config.get(stage, {})
    if not isinstance(stage_config, Mapping):
        stage_config = {}
    window = stage_config.get("window", {})
    if not isinstance(window, Mapping):
        window = {}

    legacy_length = data.get("seq_len", default_length)
    legacy_stride = data.get("stride")
    length = window.get("length", stage_config.get("seq_len", legacy_length))
    mode = str(
        window.get(
            "mode",
            stage_config.get("window_mode", default_mode if stage in config else "strided"),
        )
    ).lower()
    stride = window.get("stride", stage_config.get("stride", legacy_stride))
    windows_per_trajectory = int(
        window.get(
            "windows_per_trajectory",
            stage_config.get("windows_per_trajectory", 1),
        )
    )
    if windows_per_trajectory <= 0:
        raise ValueError("window.windows_per_trajectory must be positive")
    if length is not None:
        length = int(length)
        if length < 2:
            raise ValueError("window.length must be at least 2")
    if stride is not None:
        stride = int(stride)
        if stride <= 0:
            raise ValueError("window.stride must be positive")
    if mode not in {
        "full",
        "full_trajectory",
        "random",
        "random_contiguous",
        "strided",
        "contiguous",
    }:
        raise ValueError("window.mode must be full, random_contiguous, or strided")
    if mode in {"strided", "contiguous"} and stride is None:
        stride = length
    if mode in {"strided", "contiguous"} and stride is None:
        raise ValueError("window.stride or window.length is required for strided windows")
    return {
        "length": length,
        "mode": mode,
        "stride": stride,
        "windows_per_trajectory": windows_per_trajectory,
        "max_train_windows": stage_config.get(
            "max_train_windows", data.get("max_train_windows", data.get("max_windows"))
        ),
        "max_eval_windows": stage_config.get(
            "max_eval_windows", data.get("max_eval_windows", data.get("max_windows"))
        ),
    }


def _starts(
    length: int,
    seq_len: int | None,
    stride: int | None,
    *,
    mode: str = "strided",
    windows_per_trajectory: int = 1,
    rng: random.Random | None = None,
) -> Iterable[tuple[int, int]]:
    """Yield ``(start, window_length)`` pairs for one trajectory."""

    if length < 2:
        return
    normalized = str(mode).lower()
    if normalized in {"full", "full_trajectory"}:
        if seq_len is not None and seq_len > length:
            return
        yield 0, length if seq_len is None else seq_len
        return
    if seq_len is None or seq_len < 2:
        raise ValueError("window.length must be at least 2 unless mode='full'")
    if length < seq_len:
        return
    if normalized in {"strided", "contiguous"}:
        step = int(stride or seq_len)
        for start in range(0, length - seq_len + 1, step):
            yield start, seq_len
        return
    if normalized in {"random", "random_contiguous"}:
        candidates = list(range(0, length - seq_len + 1))
        (rng or random.Random(0)).shuffle(candidates)
        for start in candidates[: min(windows_per_trajectory, len(candidates))]:
            yield start, seq_len
        return
    raise ValueError(f"Unknown window mode: {mode!r}")


def build_window_refs(
    trajectories: Sequence[LazyTrajectory],
    *,
    seq_len: int | None,
    stride: int | None,
    mode: str = "strided",
    windows_per_trajectory: int = 1,
    seed: int = 0,
    max_windows: int | None = None,
) -> list[WindowRef]:
    """Index windows without decoding any image or action array."""

    refs: list[WindowRef] = []
    for trajectory_index, trajectory in enumerate(trajectories):
        rng = random.Random(int(seed) + 1_000_003 * (trajectory_index + 1))
        for start, window_length in _starts(
            trajectory.frame_count,
            seq_len,
            stride,
            mode=mode,
            windows_per_trajectory=windows_per_trajectory,
            rng=rng,
        ):
            if max_windows is not None and len(refs) >= int(max_windows):
                return refs
            refs.append(WindowRef(trajectory, int(start), int(window_length)))
    return refs


def load_window_batch(
    runtime: DownstreamRuntime,
    refs: Sequence[WindowRef],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and encode only one lazy window batch."""

    if not refs:
        raise ValueError("Cannot load an empty window batch")
    observations, actions = zip(
        *(ref.trajectory.load_window(ref.start, ref.seq_len) for ref in refs),
        strict=True,
    )
    batch_observations = torch.stack(observations)
    batch_actions = torch.stack(actions).to(runtime.device, non_blocking=True)
    states, latent = extract_latent_actions_batch(runtime, batch_observations)
    return states, batch_actions, latent


@torch.inference_mode()
def extract_action_windows(
    runtime: DownstreamRuntime,
    trajectories: Sequence[Trajectory],
    *,
    seq_len: int | None,
    stride: int | None,
    mode: str = "strided",
    windows_per_trajectory: int = 1,
    seed: int = 0,
    max_windows: int | None = None,
) -> list[EncodedActionWindow]:
    """Extract aligned windows while releasing model tensors after each one."""

    windows: list[EncodedActionWindow] = []
    for trajectory_index, trajectory in enumerate(trajectories):
        rng = random.Random(int(seed) + 1_000_003 * (trajectory_index + 1))
        for start, window_length in _starts(
            trajectory.observations.shape[0],
            seq_len,
            stride,
            mode=mode,
            windows_per_trajectory=windows_per_trajectory,
            rng=rng,
        ):
            if max_windows is not None and len(windows) >= int(max_windows):
                return windows
            observations = trajectory.observations[start : start + window_length]
            states, latent = extract_latent_actions(runtime, observations)
            actions = trajectory.actions[start : start + window_length - 1].float().cpu()
            if latent.shape[0] != actions.shape[0]:
                raise ValueError(
                    f"Transition mismatch for {trajectory.trajectory_id}@{start}: "
                    f"latent={latent.shape[0]}, actions={actions.shape[0]}"
                )
            windows.append(
                EncodedActionWindow(
                    group_id=f"{trajectory.trajectory_id}:{start}",
                    trajectory_id=trajectory.trajectory_id,
                    start=start,
                    states=states,
                    latent_actions=latent,
                    actions=actions,
                )
            )
    return windows


def windows_to_pairs(
    windows: Sequence[EncodedActionWindow], *, max_pairs: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Flatten windows into transition pairs for Linear Probing."""

    features: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    groups: list[str] = []
    count = 0
    for window in windows:
        for index, (latent, action) in enumerate(
            zip(window.latent_actions, window.actions, strict=True)
        ):
            if max_pairs is not None and count >= int(max_pairs):
                break
            features.append(latent)
            actions.append(action)
            groups.append(f"{window.group_id}:{index}")
            count += 1
        if max_pairs is not None and count >= int(max_pairs):
            break
    if not features:
        raise ValueError("No transition pairs were available for downstream extraction")
    return torch.stack(features).float(), torch.stack(actions).float(), groups


def extraction_metadata(
    runtime: DownstreamRuntime,
    *,
    dataset: Any,
    split: str,
    seq_len: int,
    stride: int,
) -> dict[str, Any]:
    return {
        "checkpoint": str(runtime.checkpoint),
        "training_run": runtime.checkpoint.parent.name,
        "model": runtime.payload.get("model", {}),
        "representation": runtime.payload.get("representation", {}),
        "dataset": str(dataset),
        "split": str(split),
        "seq_len": int(seq_len),
        "stride": int(stride),
    }


__all__ = [
    "EncodedActionWindow",
    "WindowRef",
    "build_window_refs",
    "extraction_metadata",
    "extract_action_windows",
    "load_window_batch",
    "windows_to_pairs",
]
