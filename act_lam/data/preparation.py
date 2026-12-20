"""Generic staged dataset preparation and finalized-dataset validation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .prepared_dataset import (
    MANIFEST_INDEX_FILENAME,
    build_manifest_index,
    validate_manifest_index,
)
from .registry import DatasetRegistry


# Runtime modes all have the same postcondition: a validated finalized dataset.
# Intermediate extraction remains available through the staged CLI instead.
PREPARATION_MODES = {"auto", "readonly", "prepare", "finalize"}
PREPARATION_METADATA_KEY = "preparation"
PREPARATION_FINGERPRINT_KEY = "preparation_fingerprint"

# Only settings consumed by each preparation plugin belong in its identity.
# Runtime window and parallelism settings are deliberately excluded.
_FINGERPRINT_FIELDS = {
    "ssv2": (
        "frames_root",
        "manifest_splits",
        "train_sample_downsample_rate",
        "val_sample_downsample_rate",
        "test_sample_downsample_rate",
    ),
    "rt1": (
        "frames_root",
        "camera_key",
        "splits",
        "max_episodes",
        "val_ratio",
        "seed",
        "sample_downsample_rate",
    ),
    "loopnav": ("frames_root", "split_ratio", "seed"),
    "recon": ("frames_root", "split_dir", "include_pose"),
}

_FIXED_PREPARATION_DEFAULTS = {
    "camera_key": "image",
    "splits": ("train",),
    "manifest_splits": ("train", "validation"),
    "max_episodes": None,
    "val_ratio": 0.1,
    "split_ratio": 0.8,
    "sample_downsample_rate": 1,
    "train_sample_downsample_rate": 1,
    "val_sample_downsample_rate": 10,
    "test_sample_downsample_rate": 1,
    "include_pose": False,
    "split_dir": None,
}


class DatasetPreparationError(RuntimeError):
    """Raised when a dataset cannot satisfy the requested preparation policy."""


def canonical_dataset_name(name: str) -> str:
    return DatasetRegistry.canonical_name(name)


def dataset_root(data_root: str | Path, name: str) -> Path:
    return Path(data_root).expanduser() / canonical_dataset_name(name)


def _plugin(name: str) -> Any:
    return DatasetRegistry.get(name).plugin


def download_dataset(name: str, data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    _preparation_config(name, kwargs)
    result = _plugin(name).download(str(Path(data_root).expanduser()), **kwargs)
    return dict(result)


def extract_dataset(name: str, data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    _preparation_config(name, kwargs)
    result = _plugin(name).extract(str(Path(data_root).expanduser()), **kwargs)
    return dict(result)


def finalize_dataset(name: str, data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    canonical = canonical_dataset_name(name)
    _preparation_config(canonical, kwargs)
    result = dict(_plugin(canonical).finalize(str(Path(data_root).expanduser()), **kwargs))
    _write_preparation_metadata(
        dataset_root(data_root, canonical),
        canonical,
        _preparation_config(canonical, kwargs),
    )
    return result


def _json_value(value: Any) -> Any:
    """Convert config values into deterministic JSON-compatible values."""

    if isinstance(value, Path):
        return str(value.expanduser())
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, set):
        return sorted(_json_value(item) for item in value)
    return value


def _preparation_config(name: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return only settings that change finalized dataset contents."""

    canonical = canonical_dataset_name(name)
    default_manifest_splits = (
        ("train", "validation", "test")
        if canonical == "ssv2"
        else ("train", "validation")
    )
    values = {
        "dataset": canonical,
        "frames_root": kwargs.get("frames_root"),
        "camera_key": kwargs.get("camera_key", "image"),
        "splits": tuple(kwargs.get("splits") or ("train",)),
        "manifest_splits": tuple(
            kwargs.get("manifest_splits") or default_manifest_splits
        ),
        "max_episodes": kwargs.get("max_episodes"),
        "val_ratio": kwargs.get("val_ratio", 0.1),
        "split_ratio": kwargs.get("split_ratio", 0.8),
        "seed": kwargs.get("seed", 42),
        "sample_downsample_rate": kwargs.get("sample_downsample_rate", 1),
        "train_sample_downsample_rate": kwargs.get("train_sample_downsample_rate", 1),
        "val_sample_downsample_rate": kwargs.get("val_sample_downsample_rate", 10),
        "test_sample_downsample_rate": kwargs.get("test_sample_downsample_rate", 1),
        "include_pose": kwargs.get("include_pose", False),
        "split_dir": kwargs.get("split_dir"),
    }
    fixed_defaults = dict(_FIXED_PREPARATION_DEFAULTS)
    fixed_defaults["manifest_splits"] = default_manifest_splits
    for field, expected in fixed_defaults.items():
        if field in _FINGERPRINT_FIELDS.get(canonical, ()):
            continue
        actual = values[field]
        if _json_value(actual) != _json_value(expected):
            raise DatasetPreparationError(
                f"Preparation option {field!r} is not supported for dataset "
                f"{canonical!r}; expected {expected!r}, got {actual!r}"
            )
    fields = {"dataset", *_FINGERPRINT_FIELDS.get(canonical, ())}
    return _json_value({key: values[key] for key in values if key in fields})


def preparation_fingerprint(name: str, kwargs: Mapping[str, Any]) -> str:
    config = _preparation_config(name, kwargs)
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _read_dataset_info(root: Path) -> dict[str, Any]:
    path = root / "dataset_info.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetPreparationError(f"Invalid dataset metadata: {path}") from exc
    if not isinstance(value, Mapping):
        raise DatasetPreparationError(f"Dataset metadata must be an object: {path}")
    return dict(value)


def _write_preparation_metadata(
    root: Path,
    name: str,
    config: Mapping[str, Any],
) -> None:
    """Record the preparation identity after a successful finalize."""

    path = root / "dataset_info.json"
    metadata = _read_dataset_info(root)
    metadata[PREPARATION_METADATA_KEY] = dict(config)
    metadata[PREPARATION_FINGERPRINT_KEY] = preparation_fingerprint(name, config)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _preparation_matches(name: str, root: Path, kwargs: Mapping[str, Any]) -> bool:
    metadata = _read_dataset_info(root)
    expected = preparation_fingerprint(name, kwargs)
    return metadata.get(PREPARATION_FINGERPRINT_KEY) == expected


def prepare_dataset(name: str, data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Compatibility wrapper for extract followed by finalization."""

    extract_result = extract_dataset(name, data_root, **kwargs)
    finalize_result = finalize_dataset(name, data_root, **kwargs)
    return {**extract_result, "finalization": finalize_result}


def processed_available(name: str, data_root: str | Path) -> bool:
    root = dataset_root(data_root, name)
    return all(
        (root / filename).is_file()
        for filename in ("manifest.jsonl", MANIFEST_INDEX_FILENAME, ".complete")
    )


def finalized_without_index(name: str, data_root: str | Path) -> bool:
    root = dataset_root(data_root, name)
    return (
        (root / "manifest.jsonl").is_file()
        and not (root / MANIFEST_INDEX_FILENAME).is_file()
        and (root / ".complete").is_file()
    )


def validate_dataset(name: str, data_root: str | Path) -> dict[str, Any]:
    root = dataset_root(data_root, name)
    try:
        index_status = validate_manifest_index(root)
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        raise DatasetPreparationError(
            f"Dataset {canonical_dataset_name(name)!r} is not ready under {root}: {exc}"
        ) from exc
    return {
        "dataset": canonical_dataset_name(name),
        "status": "ready",
        "root": str(root),
        "records": int(index_status["records"]),
    }


@contextmanager
def _dataset_lock(data_root: Path, name: str) -> Iterator[None]:
    data_root.mkdir(parents=True, exist_ok=True)
    lock_path = data_root / f".act_lam-{canonical_dataset_name(name)}-prepare.lock"
    with lock_path.open("a", encoding="ascii") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def ensure_dataset_ready(
    name: str,
    data_root: str | Path,
    *,
    mode: str = "auto",
    accept_license: bool = True,
    workers: int = 8,
    max_episodes: int | None = None,
    camera_key: str = "image",
    splits: Sequence[str] = ("train",),
    manifest_splits: Sequence[str] | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    seq_len: int = 16,
    frame_skip: int = 1,
    val_ratio: float = 0.1,
    seed: int = 42,
    overwrite: bool = False,
    include_pose: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Ensure one dataset has a validated, finalized manifest."""

    if mode not in PREPARATION_MODES:
        raise ValueError(
            f"Unknown preparation mode {mode!r}; choose from {sorted(PREPARATION_MODES)}"
        )
    canonical = canonical_dataset_name(name)
    root = Path(data_root).expanduser()
    plugin_kwargs = {
        "accept_license": accept_license,
        "workers": workers,
        "max_episodes": max_episodes,
        "camera_key": camera_key,
        "splits": tuple(splits),
        "manifest_splits": (
            tuple(manifest_splits)
            if manifest_splits is not None
            else (("train", "validation", "test") if canonical == "ssv2" else ("train", "validation"))
        ),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "seq_len": seq_len,
        "frame_skip": frame_skip,
        "val_ratio": val_ratio,
        "seed": seed,
        "overwrite": overwrite,
        "include_pose": include_pose,
        **kwargs,
    }
    finalized_root = dataset_root(root, canonical)
    if processed_available(canonical, root) and _preparation_matches(
        canonical, finalized_root, plugin_kwargs
    ):
        return validate_dataset(canonical, root)
    if processed_available(canonical, root) and mode == "readonly":
        raise DatasetPreparationError(
            f"Dataset {canonical!r} is finalized but its preparation fingerprint does not "
            "match the requested configuration; run an explicit prepare/finalize command"
        )
    if finalized_without_index(canonical, root):
        if mode == "readonly":
            raise DatasetPreparationError(
                f"Dataset {canonical!r} has a finalized manifest but no "
                f"{MANIFEST_INDEX_FILENAME}; finalize again before readonly loading"
            )
        with _dataset_lock(root, canonical):
            if finalized_without_index(canonical, root):
                build_manifest_index(dataset_root(root, canonical))
            return validate_dataset(canonical, root)
    if mode == "readonly":
        raise DatasetPreparationError(
            f"Dataset {canonical!r} is not finalized under {dataset_root(root, canonical)}; "
            "preparation.mode=readonly forbids download or preprocessing"
        )

    with _dataset_lock(root, canonical):
        if processed_available(canonical, root) and _preparation_matches(
            canonical, finalized_root, plugin_kwargs
        ):
            return validate_dataset(canonical, root)
        if processed_available(canonical, root) and mode == "readonly":
            raise DatasetPreparationError(
                f"Dataset {canonical!r} is finalized but its preparation fingerprint does not "
                "match the requested configuration; run an explicit prepare/finalize command"
            )
        if mode == "auto":
            download_dataset(canonical, root, **plugin_kwargs)
        if mode in {"auto", "prepare"}:
            extract_dataset(canonical, root, **plugin_kwargs)
        if mode in {"auto", "prepare", "finalize"}:
            finalize_dataset(canonical, root, **plugin_kwargs)
        if not processed_available(canonical, root):
            raise DatasetPreparationError(
                f"Preparation did not produce a finalized manifest for {canonical!r}"
            )
        return validate_dataset(canonical, root)


def ensure_datasets_ready(
    names: Sequence[str],
    data_root: str | Path,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    canonical_names = list(dict.fromkeys(canonical_dataset_name(name) for name in names))
    return [ensure_dataset_ready(name, data_root, **kwargs) for name in canonical_names]


def preparation_status(
    name: str,
    data_root: str | Path,
) -> Mapping[str, Any]:
    """Return a non-mutating status record for CLI and diagnostics."""

    root = dataset_root(data_root, name)
    return {
        "dataset": canonical_dataset_name(name),
        "root": str(root),
        "source_exists": root.joinpath(".source").is_dir(),
        "manifest_exists": (root / "manifest.jsonl").is_file(),
        "ready": processed_available(name, data_root),
    }


__all__ = [
    "DatasetPreparationError",
    "PREPARATION_MODES",
    "canonical_dataset_name",
    "dataset_root",
    "download_dataset",
    "ensure_dataset_ready",
    "ensure_datasets_ready",
    "extract_dataset",
    "finalize_dataset",
    "finalized_without_index",
    "prepare_dataset",
    "preparation_status",
    "processed_available",
    "preparation_fingerprint",
    "validate_dataset",
]
