from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .mixed_dataset import MixedBatchSampler, MixedDataset, collate_mixed_batch
from .preparation import ensure_datasets_ready
from .prepared_dataset import PreparedFrameDataset, validate_manifest_index
from .registry import DatasetRegistry
from ..utils.reproducibility import seed_worker


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    val: DataLoader


def _as_dict(config: Any) -> dict[str, Any]:
    if isinstance(config, dict):
        return config
    try:
        from omegaconf import OmegaConf

        value = OmegaConf.to_container(config, resolve=True)
        if not isinstance(value, dict):
            raise TypeError("Hydra config must resolve to a mapping")
        return value
    except ImportError as exc:
        raise TypeError("Non-dict configs require omegaconf") from exc


def _canonical_name(name: str) -> str:
    try:
        return DatasetRegistry.canonical_name(name)
    except ValueError:
        # A finalized external dataset does not need a runtime plugin. Its
        # preparation plugin is only needed when the CLI creates the data.
        value = str(name).strip()
        if not value:
            raise ValueError("Dataset name cannot be empty")
        return value


def _dataset_specs(data: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    explicit = data.get("datasets")
    if explicit is not None:
        if not isinstance(explicit, list) or not explicit:
            raise ValueError("data.datasets must be a non-empty list")
        specs: list[dict[str, Any]] = []
        for index, raw_spec in enumerate(explicit):
            if not isinstance(raw_spec, Mapping):
                raise TypeError(f"data.datasets[{index}] must be a mapping")
            name = str(raw_spec.get("name", "")).strip()
            root = str(raw_spec.get("root", "")).strip()
            if not name or not root:
                raise ValueError(
                    f"data.datasets[{index}] requires non-empty name and root"
                )
            specs.append(
                {
                    "name": _canonical_name(name),
                    "root": Path(root).expanduser(),
                    "ratio": float(raw_spec.get("ratio", 1.0)),
                    "params": dict(raw_spec),
                    "train_split": str(raw_spec.get("train_split", "train")),
                    "val_split": raw_spec.get("val_split", "validation"),
                    "window_mode": str(
                        raw_spec.get("window_mode", data.get("window_mode", "contiguous"))
                    ),
                    "frame_skip": int(
                        raw_spec.get("frame_skip", data.get("frame_skip", 1))
                    ),
                    "window_stride": raw_spec.get(
                        "window_stride", data.get("window_stride")
                    ),
                }
            )
        return specs, True

    data_root = data.get("root")
    if not isinstance(data_root, str) or not data_root.strip():
        raise ValueError("data.root is required when data.datasets is absent")
    names = list(data.get("dataset_names", ["ssv2"]))
    ratios = list(data.get("ratios", [1.0] * len(names)))
    if len(names) != len(ratios):
        raise ValueError("data.dataset_names and data.ratios must have the same length")
    specs = []
    for name, ratio in zip(names, ratios, strict=True):
        canonical = _canonical_name(str(name))
        specs.append(
            {
                "name": canonical,
                "root": Path(data_root).expanduser() / canonical,
                "ratio": float(ratio),
                "params": {},
                "train_split": "train",
                "val_split": "validation",
                "window_mode": str(data.get("window_mode", "contiguous")),
                "frame_skip": int(data.get("frame_skip", 1)),
                "window_stride": data.get("window_stride"),
            }
        )
    return specs, False


def _preparation_kwargs(
    data: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    preparation = data.get("preparation", {})
    if not isinstance(preparation, Mapping):
        raise TypeError("data.preparation must be a mapping")

    # Dataset-specific settings live on each explicit data.datasets entry.
    spec_params = dict(spec.get("params", {})) if spec is not None else {}

    def dataset_value(name: str, default: Any) -> Any:
        if name in spec_params and spec_params[name] is not None:
            return spec_params[name]
        if name in data and data[name] is not None:
            return data[name]
        return default

    return {
        "mode": str(preparation.get("mode", "readonly")),
        "accept_license": bool(preparation.get("accept_license", True)),
        "source_dir": preparation.get("source_dir"),
        "source_url": preparation.get("source_url"),
        "workers": int(preparation.get("workers", 8)),
        "max_episodes": preparation.get("max_episodes"),
        "camera_key": str(
            dataset_value("camera_key", preparation.get("camera_key", "image"))
        ),
        "frames_root": dataset_value("frames_root", None),
        "splits": tuple(preparation.get("splits", ("train",))),
        "manifest_splits": tuple(
            dataset_value(
                "manifest_splits", preparation.get("manifest_splits", ("train", "validation"))
            )
        ),
        "shard_index": int(preparation.get("shard_index", 0)),
        "num_shards": int(preparation.get("num_shards", 1)),
        "seq_len": int(data.get("seq_len", 16)),
        "frame_skip": int(dataset_value("frame_skip", data.get("frame_skip", 1))),
        "split_ratio": float(dataset_value("split_ratio", 0.8)),
        "val_ratio": float(dataset_value("val_ratio", 0.1)),
        "train_sample_downsample_rate": int(
            dataset_value("train_sample_downsample_rate", 1)
        ),
        "val_sample_downsample_rate": int(
            dataset_value("val_sample_downsample_rate", 10)
        ),
        "sample_downsample_rate": int(dataset_value("sample_downsample_rate", 1)),
        "include_pose": bool(dataset_value("include_pose", preparation.get("include_pose", False))),
        "split_dir": dataset_value("split_dir", None),
        "min_dist_cat": int(dataset_value("min_dist_cat", 3)),
        "max_dist_cat": int(dataset_value("max_dist_cat", 10)),
        "goals_per_obs": int(dataset_value("goals_per_obs", 1)),
        "traj_stride": int(dataset_value("traj_stride", 1)),
        "seed": int(cfg.get("seed", 42)),
    }


def _validate_explicit_roots(specs: list[dict[str, Any]]) -> None:
    for spec in specs:
        validate_manifest_index(spec["root"])


def _build_runtime_from_spec(
    spec: Mapping[str, Any],
    *,
    split: str,
    image_size: int,
    seq_len: int,
    seed: int,
    load_actions: bool,
) -> PreparedFrameDataset:
    params = dict(spec.get("params", {}))
    name = str(spec["name"])
    try:
        registration = DatasetRegistry.get(name)
    except ValueError:
        registration = None
    sampler = None
    if registration is not None and registration.window_sampler_factory is not None:
        sampler = registration.window_sampler_factory(
            split=str(split),
            seq_len=seq_len,
            frame_skip=int(spec.get("frame_skip", 1)),
            window_mode=str(spec.get("window_mode", "contiguous")),
            window_stride=spec.get("window_stride"),
            seed=seed,
            params=params,
        )
    return PreparedFrameDataset(
        spec["root"],
        split=str(split),
        image_size=image_size,
        seq_len=seq_len,
        frame_skip=int(spec.get("frame_skip", 1)),
        window_mode=str(spec.get("window_mode", "contiguous")),
        window_stride=spec.get("window_stride"),
        window_sampler=sampler,
        load_actions=load_actions,
    )


def build_dataset_runtime(
    data: Mapping[str, Any],
    dataset_name: str,
    *,
    split: str,
    seq_len: int,
    image_size: int,
    seed: int = 42,
    preparation_seed: int | None = None,
) -> PreparedFrameDataset:
    """Build the same manifest-backed runtime used by training and evaluation."""

    specs, _ = _dataset_specs(data)
    canonical = _canonical_name(dataset_name)
    for spec in specs:
        if str(spec["name"]) == canonical:
            # Direct evaluation entrypoints use this function without going
            # through build_dataloaders(). Reuse the exact readonly preparation
            # check here so a stale manifest cannot be evaluated silently.
            try:
                DatasetRegistry.get(canonical)
            except ValueError:
                # External finalized roots have no ACT-LAM preparation plugin and
                # therefore cannot have a ACT-LAM preparation fingerprint.
                pass
            else:
                ensure_datasets_ready(
                    [canonical],
                    spec["root"].parent,
                    **_preparation_kwargs(
                        data,
                        {"seed": int(seed if preparation_seed is None else preparation_seed)},
                        spec=spec,
                    ),
                )
            return _build_runtime_from_spec(
                spec,
                split=split,
                image_size=image_size,
                seq_len=seq_len,
                seed=seed,
                load_actions=str(data.get("mode", "pretraining")) == "downstream",
            )
    raise KeyError(
        f"Dataset {dataset_name!r} is missing from data.datasets; available: "
        f"{[spec['name'] for spec in specs]}"
    )


def _build_split_dataset(
    specs: list[dict[str, Any]],
    *,
    split_key: str,
    image_size: int,
    seq_len: int,
    seed: int,
    load_actions: bool,
) -> list[PreparedFrameDataset]:
    datasets: list[PreparedFrameDataset] = []
    for spec in specs:
        split = spec[split_key]
        if split is None:
            continue
        datasets.append(
            _build_runtime_from_spec(
                spec,
                split=str(split),
                image_size=image_size,
                seq_len=seq_len,
                seed=seed,
                load_actions=load_actions,
            )
        )
    if not datasets:
        raise ValueError(f"No datasets provide a {split_key} split")
    return datasets


def build_dataloaders(config: Any) -> DataLoaders:
    cfg = _as_dict(config)
    data = cfg.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("The runtime config must contain a data mapping")
    specs, explicit = _dataset_specs(data)
    data_mode = str(data.get("mode", "pretraining")).strip().lower()
    if data_mode not in {"pretraining", "downstream"}:
        raise ValueError("data.mode must be 'pretraining' or 'downstream'")
    load_actions = data_mode == "downstream"
    names = [str(spec["name"]) for spec in specs]
    ratios = [float(spec["ratio"]) for spec in specs]
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("All dataset ratios must be positive")

    if explicit:
        for spec in specs:
            preparation_kwargs = _preparation_kwargs(data, cfg, spec=spec)
            # Registered datasets must check their fingerprint in readonly mode.
            # Unknown names remain supported as externally prepared roots.
            try:
                DatasetRegistry.get(spec["name"])
            except ValueError:
                if preparation_kwargs["mode"] != "readonly":
                    raise
            else:
                ensure_datasets_ready(
                    [spec["name"]],
                    spec["root"].parent,
                    **preparation_kwargs,
                )
        _validate_explicit_roots(specs)
    else:
        for spec in specs:
            ensure_datasets_ready(
                [spec["name"]],
                data["root"],
                **_preparation_kwargs(data, cfg, spec=spec),
            )
    train_datasets = _build_split_dataset(
        specs,
        split_key="train_split",
        image_size=int(data.get("image_size", 256)),
        seq_len=int(data.get("seq_len", 16)),
        seed=int(cfg.get("seed", 42)),
        load_actions=load_actions,
    )
    val_datasets = _build_split_dataset(
        specs,
        split_key="val_split",
        image_size=int(data.get("image_size", 256)),
        seq_len=int(data.get("seq_len", 16)),
        seed=int(cfg.get("seed", 42)),
        load_actions=load_actions,
    )
    if len(train_datasets) != len(specs) or len(val_datasets) != len(specs):
        raise ValueError("All configured datasets must provide train and val splits")

    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    train_mixed = MixedDataset(train_datasets)
    val_mixed = MixedDataset(val_datasets)
    seed = int(cfg.get("seed", 42))
    batch_size = int(data.get("batch_size", 4))
    val_batch_size = int(data.get("val_batch_size", batch_size))
    train_sampler = MixedBatchSampler(
        train_mixed.dataset_lengths,
        ratios,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        num_replicas=world_size,
        rank=rank,
    )
    val_sampler = MixedBatchSampler(
        val_mixed.dataset_lengths,
        ratios,
        batch_size=val_batch_size,
        shuffle=False,
        seed=seed,
        num_replicas=world_size,
        rank=rank,
    )
    workers = int(data.get("num_workers", 4))
    loader_kwargs = {
        "num_workers": workers,
        "pin_memory": bool(data.get("pin_memory", True)),
        "collate_fn": partial(
            collate_mixed_batch,
            include_actions=load_actions,
        ),
        "persistent_workers": workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_generator = torch.Generator()
    train_generator.manual_seed(seed + 100_000 + rank)
    val_generator = torch.Generator()
    val_generator.manual_seed(seed + 200_000 + rank)
    return DataLoaders(
        train=DataLoader(
            train_mixed,
            batch_sampler=train_sampler,
            generator=train_generator,
            **loader_kwargs,
        ),
        val=DataLoader(
            val_mixed,
            batch_sampler=val_sampler,
            generator=val_generator,
            **loader_kwargs,
        ),
    )


__all__ = ["DataLoaders", "build_dataset_runtime", "build_dataloaders"]
