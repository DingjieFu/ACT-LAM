"""Full validation for finalized prepared datasets."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .prepared_dataset import list_frame_files, read_manifest


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON file: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"JSON file must contain an object: {path}")
    return value


def _validate_record(
    root: Path,
    record: Mapping[str, Any],
    *,
    check_rgb: bool,
    check_actions: bool,
    require_actions: bool,
    check_pose: bool,
) -> dict[str, Any]:
    folder = root / str(record["folder"])
    frame_count = int(record["frame_count"])
    frame_files = list_frame_files(folder)
    if len(frame_files) != frame_count:
        raise ValueError(
            f"{record['folder']}: manifest frame_count={frame_count}, "
            f"found {len(frame_files)} frame files"
        )

    metadata_path = folder / "metadata.json"
    if metadata_path.is_file():
        metadata = _read_json(metadata_path)
        if "frame_count" in metadata and int(metadata["frame_count"]) != frame_count:
            raise ValueError(
                f"{record['folder']}: metadata frame_count does not match manifest"
            )

    if check_rgb:
        for path in frame_files:
            try:
                with Image.open(path) as image:
                    image.convert("RGB").load()
            except Exception as exc:
                raise ValueError(f"{record['folder']}: cannot decode {path.name}") from exc

    action_path = folder / "actions.npy"
    if action_path.is_file() or require_actions:
        if not action_path.is_file():
            raise ValueError(f"{record['folder']}: missing actions.npy")
        try:
            actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"{record['folder']}: cannot load actions.npy") from exc
        if actions.ndim == 1:
            actions = actions[:, None]
        if actions.ndim != 2 or actions.shape[0] != frame_count - 1:
            raise ValueError(
                f"{record['folder']}: actions shape {actions.shape} does not match "
                f"({frame_count - 1}, action_dim)"
            )
        if actions.shape[1] <= 0 or not np.isfinite(actions).all():
            raise ValueError(f"{record['folder']}: actions are empty or non-finite")

    if check_pose:
        for name in ("position.npy", "yaw.npy"):
            path = folder / name
            if not path.is_file():
                raise ValueError(f"{record['folder']}: missing {name} for include_pose")
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.shape[0] != frame_count or not np.isfinite(values).all():
                raise ValueError(
                    f"{record['folder']}: {name} does not have {frame_count} finite entries"
                )

    return {"folder": str(record["folder"]), "frame_count": frame_count}


def validate_prepared_dataset(
    root: str | Path,
    *,
    split: str | None = None,
    workers: int = 1,
    check_rgb: bool = True,
    check_actions: bool = True,
    check_pose: bool | None = None,
) -> dict[str, Any]:
    """Validate every selected finalized sequence, not just its manifest."""

    dataset_root = Path(root).expanduser()
    info_path = dataset_root / "dataset_info.json"
    info: Mapping[str, Any] = _read_json(info_path) if info_path.is_file() else {}
    storage = str(info.get("action_storage", "none"))
    require_actions = check_actions and storage == "transition"
    preparation = info.get("preparation", {})
    if check_pose is None:
        check_pose = isinstance(preparation, Mapping) and bool(
            preparation.get("include_pose", False)
        )

    records = read_manifest(dataset_root, split=split, check_files=True)
    worker_count = max(1, int(workers))
    checked: list[dict[str, Any]] = []
    if worker_count == 1:
        checked = [
            _validate_record(
                dataset_root,
                record,
                check_rgb=check_rgb,
                check_actions=check_actions,
                require_actions=require_actions,
                check_pose=check_pose,
            )
            for record in records
        ]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _validate_record,
                    dataset_root,
                    record,
                    check_rgb=check_rgb,
                    check_actions=check_actions,
                    require_actions=require_actions,
                    check_pose=check_pose,
                ): record
                for record in records
            }
            for future in as_completed(futures):
                checked.append(future.result())
        checked.sort(key=lambda item: item["folder"])

    action_dims: set[int] = set()
    if check_actions:
        for record in records:
            path = dataset_root / str(record["folder"]) / "actions.npy"
            if path.is_file():
                actions = np.load(path, mmap_mode="r", allow_pickle=False)
                action_dims.add(1 if actions.ndim == 1 else int(actions.shape[1]))
    if len(action_dims) > 1:
        raise ValueError(f"Action dimensions differ across sequences: {sorted(action_dims)}")

    return {
        "status": "valid",
        "root": str(dataset_root),
        "split": split,
        "records": len(checked),
        "frames_checked": bool(check_rgb),
        "actions_checked": bool(check_actions),
        "pose_checked": bool(check_pose),
        "action_dims": sorted(action_dims),
    }


__all__ = ["validate_prepared_dataset"]
