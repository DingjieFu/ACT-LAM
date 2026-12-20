"""VP2 downstream source download implementation.

VP2 is used by the downstream Visual Planning adaptation tasks and is not a
pretraining dataset plugin.  This module owns the Hugging Face inventory,
download, and source validation logic; command-line wrappers should only
parse arguments and call :func:`download_vp2`.
"""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download


DEFAULT_REPO = "s-tian/VP2"
ROBOSUITE_TRAINING = "vp2_training_datasets/robosuite/5k_slice_rendered_256.hdf5"


def _patterns(environment: str, include_robodesk_training: bool) -> list[str]:
    patterns: list[str] = []
    if environment in {"robosuite", "all"}:
        patterns.extend(
            [
                ROBOSUITE_TRAINING,
                "vp2_benchmark_data/robosuite_benchmark_tasks/*",
            ]
        )
    if environment in {"robodesk", "all"}:
        patterns.extend(
            [
                "vp2_benchmark_data/robodesk_benchmark_tasks/*/goals.hdf5",
                "vp2_benchmark_data/cost_classifiers/*.pt",
            ]
        )
        if include_robodesk_training:
            patterns.append("vp2_training_datasets/robodesk/*/noise_0.1_256.hdf5")
    return patterns


def _inventory(
    api: HfApi,
    repo_id: str,
    patterns: list[str],
    revision: str | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in api.list_repo_tree(
        repo_id,
        repo_type="dataset",
        revision=revision,
        recursive=True,
        expand=True,
    ):
        path = str(getattr(item, "path", ""))
        if not any(fnmatch.fnmatch(path, pattern) for pattern in patterns):
            continue
        size = getattr(item, "size", None)
        if size is None:
            continue
        records.append({"path": path, "size": int(size)})
    records.sort(key=lambda value: str(value["path"]))
    if not records:
        raise RuntimeError(f"No files matched VP2 patterns: {patterns}")
    return records


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def download_vp2(
    data_root: str | Path,
    *,
    repo_id: str = DEFAULT_REPO,
    revision: str | None = None,
    environment: str = "all",
    workers: int = 8,
    include_robodesk_training: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download and validate VP2 source files.

    Existing files are reused by ``snapshot_download``.  The source HDF5
    files remain read-only inputs; conversion into ACT-LAM trajectory records is a
    separate downstream operation.
    """

    if environment not in {"robosuite", "robodesk", "all"}:
        raise ValueError("environment must be robosuite, robodesk, or all")
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(data_root).expanduser().resolve()
    vp2_root = root / "vp2"
    raw_root = vp2_root / "raw" / "huggingface"
    raw_root.mkdir(parents=True, exist_ok=True)

    patterns = _patterns(environment, include_robodesk_training)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    records = _inventory(api, repo_id, patterns, revision)
    manifest = {
        "repo": repo_id,
        "repo_type": "dataset",
        "revision": revision,
        "environment": environment,
        "patterns": patterns,
        "files": records,
    }
    _write_json(vp2_root / "download_manifest.json", manifest)
    if dry_run:
        return {**manifest, "status": "dry_run"}

    snapshot_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=raw_root,
        allow_patterns=patterns,
        max_workers=workers,
        token=os.environ.get("HF_TOKEN"),
    )
    missing: list[str] = []
    size_errors: list[str] = []
    for record in records:
        path = raw_root / str(record["path"])
        if not path.is_file():
            missing.append(str(record["path"]))
            continue
        if path.stat().st_size != int(record["size"]):
            size_errors.append(
                f"{record['path']}: expected {record['size']}, got {path.stat().st_size}"
            )
    if missing or size_errors:
        raise RuntimeError(
            f"VP2 download validation failed: missing={missing}, size_errors={size_errors}"
        )

    result = {
        **manifest,
        "status": "source_ready",
        "root": str(raw_root),
        "snapshot_path": str(snapshot_path),
        "file_count": len(records),
        "total_bytes": sum(int(record["size"]) for record in records),
    }
    _write_json(vp2_root / "vp2_info.json", result)
    (raw_root / ".complete").write_text("source_ready\n", encoding="ascii")
    return result


__all__ = ["DEFAULT_REPO", "download_vp2"]
