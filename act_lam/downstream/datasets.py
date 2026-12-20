"""Small, downstream-only trajectory adapters.

The pretraining dataset contract is intentionally left untouched.  Downstream
datasets expose complete trajectories with observations and action labels so a
task can choose its own windows without changing ``act_lam.data``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image


_FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_SPLIT_NAMES = {"train", "training", "val", "validation", "test", "testing"}


@dataclass(frozen=True)
class Trajectory:
    """A normalized action-labelled trajectory used by downstream tasks."""

    trajectory_id: str
    observations: torch.Tensor  # [T, 3, H, W], float32 in [0, 1]
    actions: torch.Tensor  # [T-1, A], float32
    split: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.observations.ndim != 4 or self.observations.shape[1] != 3:
            raise ValueError(
                f"observations must have shape [T,3,H,W], got {tuple(self.observations.shape)}"
            )
        if self.actions.ndim != 2:
            raise ValueError(f"actions must have shape [T-1,A], got {tuple(self.actions.shape)}")
        if self.observations.shape[0] < 2:
            raise ValueError("A trajectory must contain at least two observations")
        if self.actions.shape[0] != self.observations.shape[0] - 1:
            raise ValueError(
                "Action count must equal observation count minus one: "
                f"{self.actions.shape[0]} vs {self.observations.shape[0] - 1}"
            )

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])


@dataclass(frozen=True)
class LazyTrajectory:
    """Manifest-backed trajectory that decodes only requested windows."""

    trajectory_id: str
    observations_path: Path
    actions_path: Path
    frame_count: int
    action_dim_value: int
    split: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.frame_count < 2:
            raise ValueError("A lazy trajectory must contain at least two frames")
        if self.action_dim_value <= 0:
            raise ValueError("A lazy trajectory must have a positive action dimension")

    @property
    def action_dim(self) -> int:
        return int(self.action_dim_value)

    def _frame_path(self, index: int) -> Path:
        if index < 0 or index >= self.frame_count:
            raise IndexError(f"Frame index {index} is outside [0, {self.frame_count})")
        preferred = self.observations_path / f"frame_{index:06d}.jpg"
        if preferred.is_file():
            return preferred
        for suffix in _FRAME_SUFFIXES:
            candidate = self.observations_path / f"frame_{index:06d}{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Missing frame {index} for trajectory {self.trajectory_id}: "
            f"{self.observations_path}"
        )

    def load_window(self, start: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode one RGB window and read its aligned actions."""

        start = int(start)
        seq_len = int(seq_len)
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if start < 0 or start + seq_len > self.frame_count:
            raise ValueError(
                f"Window {self.trajectory_id}@{start} with length {seq_len} "
                f"does not fit frame_count={self.frame_count}"
            )
        if not self.observations_path.is_dir():
            raise FileNotFoundError(self.observations_path)
        if not self.actions_path.is_file():
            raise FileNotFoundError(self.actions_path)
        frames = _load_frames(
            [self._frame_path(index) for index in range(start, start + seq_len)]
        ).float().div_(255.0)
        actions = np.load(self.actions_path, mmap_mode="r", allow_pickle=False)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"Action array for {self.trajectory_id} has invalid shape {actions.shape}"
            )
        if actions.shape[0] < start + seq_len - 1:
            raise ValueError(
                f"Action array for {self.trajectory_id} is shorter than window end "
                f"{start + seq_len - 1}"
            )
        window_actions = torch.from_numpy(
            np.asarray(actions[start : start + seq_len - 1], dtype=np.float32).copy()
        )
        return frames.contiguous(), window_actions.contiguous()


def _split_name(value: Any, default: str = "train") -> str:
    name = str(value or default).lower()
    if name == "val":
        return "validation"
    if name == "training":
        return "train"
    if name == "testing":
        return "test"
    return name


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def _load_array(path: Path, *, key: str | None = None) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        if key is not None and key in archive:
            return archive[key]
        for candidate in ("observations", "images", "frames", "actions", "action"):
            if candidate in archive:
                return archive[candidate]
        keys = list(archive.keys())
        if len(keys) == 1:
            return archive[keys[0]]
        raise ValueError(f"Cannot choose an array from {path}; keys={keys}")
    if suffix in {".pt", ".pth"}:
        value = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(value, Mapping):
            if key is not None and key in value:
                return value[key]
            for candidate in ("observations", "images", "frames", "actions", "action"):
                if candidate in value:
                    return value[candidate]
        return value
    raise ValueError(f"Unsupported trajectory array format: {path}")


def _load_frames(paths: Sequence[Path]) -> torch.Tensor:
    frames: list[torch.Tensor] = []
    for path in paths:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        frames.append(torch.from_numpy(array).permute(2, 0, 1))
    return torch.stack(frames)


def _normalize_observations(value: Any, root: Path) -> torch.Tensor:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        if path.is_dir():
            paths = sorted(p for p in path.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES)
            value = _load_frames(paths)
        else:
            value = _load_array(path, key="observations")
    elif isinstance(value, Sequence) and value and all(isinstance(item, (str, Path)) for item in value):
        paths = []
        for item in value:
            path = Path(item)
            paths.append(path if path.is_absolute() else root / path)
        value = _load_frames(paths)
    tensor = _as_tensor(value).float()
    if tensor.ndim != 4:
        raise ValueError(f"Observations must be rank 4, got {tuple(tensor.shape)}")
    if tensor.shape[-1] == 3 and tensor.shape[1] != 3:
        tensor = tensor.permute(0, 3, 1, 2)
    if tensor.shape[1] != 3:
        raise ValueError(f"Observations must have RGB channels, got {tuple(tensor.shape)}")
    if tensor.max().item() > 1.0:
        tensor = tensor / 255.0
    return tensor.clamp(0.0, 1.0).contiguous()


def _flatten_action(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        if "action" in value:
            return _flatten_action(value["action"])
        if "camera" in value:
            camera = value["camera"]
            if not isinstance(camera, Sequence) or len(camera) < 2:
                raise ValueError("Action camera field must contain two values")
            return [
                float(bool(value.get("forward", False))),
                float(bool(value.get("jump", False))),
                float(camera[0]),
                float(camera[1]),
            ]
        numeric = []
        for item in value.values():
            if isinstance(item, (bool, int, float, np.number)):
                numeric.append(float(item))
        if numeric:
            return numeric
        raise ValueError(f"Unsupported mapping action: {value!r}")
    if isinstance(value, (bool, int, float, np.number)):
        return [float(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [float(item) for item in value]
    raise ValueError(f"Unsupported action value: {value!r}")


def _normalize_actions(value: Any, root: Path, *, expected: int) -> torch.Tensor:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        value = _load_array(path, key="actions")
    if isinstance(value, torch.Tensor) or isinstance(value, np.ndarray):
        tensor = _as_tensor(value).float()
    else:
        rows = [_flatten_action(item) for item in value]
        tensor = torch.tensor(rows, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor[:, None]
    if tensor.ndim != 2:
        raise ValueError(f"Actions must be rank 2, got {tuple(tensor.shape)}")
    if tensor.shape[0] < expected:
        raise ValueError(f"Need {expected} actions, found {tensor.shape[0]}")
    return tensor[:expected].contiguous()


def _resolve_path(value: Any, root: Path) -> Any:
    if isinstance(value, (str, Path)):
        path = Path(value)
        return path if path.is_absolute() else root / path
    return value


def _from_record(record: Mapping[str, Any], root: Path, *, split: str, action_offset: int) -> Trajectory:
    trajectory_id = str(record.get("trajectory_id", record.get("id", record.get("name", "trajectory"))))
    record_split = _split_name(record.get("split", split), split)
    observations_value = record.get("observations", record.get("images", record.get("frames")))
    file_value = record.get("file")
    if observations_value is None and record.get("file") is not None:
        observations_value = _load_array(root / str(file_value), key="observations")
    observations = _normalize_observations(observations_value, root)
    actions_value = record.get("actions", record.get("action"))
    if actions_value is None and file_value is not None:
        actions_value = _load_array(root / str(file_value), key="actions")
    if actions_value is None:
        raise ValueError(f"Trajectory {trajectory_id} has no actions")
    actions = _normalize_actions(
        _resolve_path(actions_value, root),
        root,
        expected=observations.shape[0] - 1 + action_offset,
    )[action_offset:]
    if actions.shape[0] != observations.shape[0] - 1:
        raise ValueError(f"Trajectory {trajectory_id} action/observation alignment is invalid")
    metadata = dict(record.get("metadata", {}))
    metadata.update({key: value for key, value in record.items() if key not in {"observations", "images", "frames", "actions", "action", "metadata"}})
    return Trajectory(trajectory_id, observations, actions, record_split, metadata)


def _record_from_npz(path: Path, *, split: str) -> Mapping[str, Any]:
    return {
        "trajectory_id": path.stem,
        "split": split,
        "observations": path,
        "actions": path,
    }


def _records_from_meta(path: Path, *, split: str) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a list in {path}")
    frames = sorted(p for p in path.parent.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES)
    if len(frames) != len(value):
        raise ValueError(f"Frame/meta count mismatch in {path}")
    actions = [item.get("action") for item in value]
    return {
        "trajectory_id": path.parent.name,
        "split": split,
        "frames": frames,
        "actions": actions,
    }


def _infer_split(path: Path, default: str) -> str:
    for part in reversed(path.parts):
        if part.lower() in _SPLIT_NAMES:
            return _split_name(part, default)
    return _split_name(default)


def _manifest_paths(root: Path) -> list[Path]:
    """Find one root manifest or a deterministic set of nested manifests.

    VP2 stores each RoboDesk task in its own trajectory directory.  A root
    manifest takes precedence when present; otherwise nested task manifests
    are merged in memory without copying RGB files.
    """

    direct = [root / name for name in ("manifest.jsonl", "trajectories.jsonl")]
    for path in direct:
        if path.is_file():
            return [path]
    # VP2 task roots use one manifest per immediate child directory.  Check
    # this common layout before falling back to a full recursive walk.
    immediate = {
        path
        for name in ("manifest.jsonl", "trajectories.jsonl")
        for path in root.glob(f"*/{name}")
        if path.is_file()
    }
    if immediate:
        return sorted(immediate)
    paths = {
        path
        for name in ("manifest.jsonl", "trajectories.jsonl")
        for path in root.rglob(name)
        if path.is_file()
    }
    return sorted(paths)


def _manifest_record(record: Mapping[str, Any], manifest: Path, root: Path) -> dict[str, Any]:
    """Normalize paths and IDs when a trajectory comes from a nested manifest."""

    value = dict(record)
    scope = manifest.parent
    relative_scope = scope.relative_to(root)
    metadata = dict(value.get("metadata", {}))
    if relative_scope != Path("."):
        scope_name = scope.name
        task = metadata.get("task")
        if task is None and scope_name.startswith("robodesk_"):
            task = scope_name.removeprefix("robodesk_")
        metadata.setdefault("task", task or scope_name)
        metadata.setdefault("manifest_root", relative_scope.as_posix())
        record_id = str(value.get("trajectory_id", value.get("id", value.get("name", "trajectory"))))
        value["trajectory_id"] = f"{relative_scope.as_posix()}/{record_id}"

    for key in ("observations", "images", "frames", "actions", "action", "file"):
        path_value = value.get(key)
        if isinstance(path_value, (str, Path)) and not Path(path_value).is_absolute():
            # ``scope`` is already absolute for the configured data root.  Do
            # not call Path.resolve() for every record: a full RoboDesk pool
            # contains tens of thousands of RGB directories.
            value[key] = str(scope / Path(path_value))
    value["metadata"] = metadata
    return value


def _manifest_records(root: Path, split: str) -> list[Mapping[str, Any]]:
    requested_split = _split_name(split)
    records: list[Mapping[str, Any]] = []
    for manifest in _manifest_paths(root):
        with manifest.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, Mapping):
                    raise ValueError(f"Manifest line {manifest}:{line_number} is not an object")
                normalized = _manifest_record(record, manifest, root)
                if _split_name(normalized.get("split", requested_split), requested_split) == requested_split:
                    records.append(normalized)
    return records


def _sampling_group(record: Mapping[str, Any], key: str) -> str:
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    value = metadata.get(key, record.get(key))
    if value is None and key == "noise_level":
        label = str(metadata.get("source_label", ""))
        if label.startswith("noise_"):
            value = label.removeprefix("noise_")
    if value is None and key == "task":
        source_file = metadata.get("source_file")
        if source_file:
            parent = Path(str(source_file)).parent.name
            value = parent.removeprefix("robodesk_")
    return "__unknown__" if value is None else str(value)


def _select_records(records: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Apply deterministic trajectory selection without decoding observations.

    ``random`` is uniform sampling without replacement. The caller supplies
    the seed, so selected trajectory IDs are reproducible while remaining
    independent for train and validation when they use different seeds.
    """

    sampling = config.get("trajectory_sampling", {})
    if not isinstance(sampling, Mapping):
        sampling = {}
    limit_value = sampling.get("total", config.get("max_trajectories"))
    if limit_value is None:
        return list(records)
    limit = int(limit_value)
    if limit <= 0:
        raise ValueError("trajectory sampling limit must be positive when provided")
    values = list(records)
    mode = str(sampling.get("mode", "head")).lower()
    if mode not in {"head", "random", "stratified"}:
        raise ValueError("trajectory_sampling.mode must be head, random, or stratified")
    if len(values) <= limit and mode != "stratified":
        return values
    if mode == "head":
        return values[:limit]
    if mode == "random":
        seed = int(sampling.get("seed", config.get("sampling_seed", 0)))
        return random.Random(seed).sample(values, k=min(limit, len(values)))

    keys = sampling.get("group_keys", ("task", "noise_level"))
    if isinstance(keys, str):
        keys = [item.strip() for item in keys.split(",") if item.strip()]
    keys = [str(item) for item in keys]
    if not keys:
        raise ValueError("trajectory_sampling.group_keys must not be empty")
    seed = int(sampling.get("seed", config.get("sampling_seed", 0)))
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for record in values:
        group = tuple(_sampling_group(record, key) for key in keys)
        groups.setdefault(group, []).append(record)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[Mapping[str, Any]] = []
    group_names = sorted(groups)
    while len(selected) < limit:
        progressed = False
        for group_name in group_names:
            group = groups[group_name]
            if group:
                selected.append(group.pop())
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


def load_lazy_trajectories(
    config: Mapping[str, Any], *, split: str
) -> list[LazyTrajectory]:
    """Read only VP2 manifest metadata; image decoding happens per window."""

    root_value = config.get("root")
    if not root_value:
        raise ValueError("data.root is required for downstream tasks")
    root = Path(str(root_value)).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Downstream data root does not exist: {root}")
    manifests = _manifest_paths(root)
    if not manifests:
        raise FileNotFoundError(f"No trajectory manifest found under {root}")
    requested_split = _split_name(split)
    records = _select_records(_manifest_records(root, requested_split), config)
    trajectories: list[LazyTrajectory] = []
    for line_number, record in enumerate(records, 1):
        observations_value = record.get("observations")
        actions_value = record.get("actions")
        if not isinstance(observations_value, (str, Path)):
            raise ValueError(f"Trajectory {line_number} has no observations path")
        if not isinstance(actions_value, (str, Path)):
            raise ValueError(f"Trajectory {line_number} has no actions path")
        observations_path = Path(observations_value)
        actions_path = Path(actions_value)
        metadata = dict(record.get("metadata", {}))
        frame_count = int(metadata.get("frame_count", 0))
        action_dim = int(metadata.get("action_dim", 0))
        if frame_count <= 0 or action_dim <= 0:
            raise ValueError(f"Trajectory {line_number} has incomplete metadata: {metadata}")
        trajectories.append(
            LazyTrajectory(
                trajectory_id=str(record.get("trajectory_id", line_number)),
                observations_path=observations_path,
                actions_path=actions_path,
                frame_count=frame_count,
                action_dim_value=action_dim,
                split=requested_split,
                metadata=metadata,
            )
        )
    if not trajectories:
        raise ValueError(f"No action-labelled trajectories found for split={split!r} under {root}")
    action_dims = {trajectory.action_dim for trajectory in trajectories}
    if len(action_dims) != 1:
        raise ValueError(f"Action dimensions differ across trajectories: {sorted(action_dims)}")
    return trajectories


def _iter_records(root: Path, split: str) -> Iterable[Mapping[str, Any]]:
    manifests = _manifest_paths(root)
    if manifests:
        yield from _manifest_records(root, split)
        return
    npz_files = sorted(root.rglob("*.npz"))
    if npz_files:
        for path in npz_files:
            yield _record_from_npz(path, split=_infer_split(path, split))
        return
    for meta_path in sorted(root.rglob("meta.json")):
        yield _records_from_meta(meta_path, split=_infer_split(meta_path, split))


def load_trajectories(config: Mapping[str, Any], *, split: str) -> list[Trajectory]:
    """Load action-labelled trajectories from a downstream data root."""

    root_value = config.get("root")
    if not root_value:
        raise ValueError("data.root is required for downstream tasks")
    root = Path(str(root_value)).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Downstream data root does not exist: {root}")
    action_offset = int(config.get("action_offset", 0))
    records = _select_records(list(_iter_records(root, split)), config)
    trajectories: list[Trajectory] = []
    for record in records:
        record_split = _split_name(record.get("split", split), split)
        if record_split != _split_name(split):
            continue
        trajectories.append(_from_record(record, root, split=split, action_offset=action_offset))
    if not trajectories:
        raise ValueError(f"No action-labelled trajectories found for split={split!r} under {root}")
    action_dims = {trajectory.action_dim for trajectory in trajectories}
    if len(action_dims) != 1:
        raise ValueError(f"Action dimensions differ across trajectories: {sorted(action_dims)}")
    return trajectories


__all__ = ["LazyTrajectory", "Trajectory", "load_lazy_trajectories", "load_trajectories"]
