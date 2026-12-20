"""Convert a VP2/robomimic HDF5 file to ACT-LAM downstream trajectories.

The converter is intentionally downstream-only.  It reads the source HDF5
without modifying it and writes one action-labelled trajectory at a time.
Official ``mask/train`` and ``mask/valid`` entries are preferred; when no
mask is present, a deterministic trajectory-level 90/10 split is used.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
from PIL import Image


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    return str(value)


def _json_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _split_names(handle: h5py.File, seed: int) -> dict[str, set[str]]:
    if "mask" in handle and "train" in handle["mask"]:
        train = {_decode(item) for item in handle["mask"]["train"][...]}
        valid_key = "valid" if "valid" in handle["mask"] else "validation"
        valid = (
            {_decode(item) for item in handle["mask"][valid_key][...]}
            if valid_key in handle["mask"]
            else set()
        )
        return {"train": train, "validation": valid}

    names = sorted(str(name) for name in handle["data"].keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    valid_count = max(1, int(round(len(names) * 0.1))) if len(names) > 1 else 0
    return {"train": set(names[valid_count:]), "validation": set(names[:valid_count])}


def _action_indices(value: str | None, dim: int) -> list[int]:
    if not value:
        return list(range(dim))
    indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not indices or any(item < 0 or item >= dim for item in indices):
        raise ValueError(f"--action-indices must be valid indices in [0, {dim})")
    return indices


def _find_image_key(obs: h5py.Group, camera: str) -> str:
    if camera in obs:
        return camera
    candidates = [name for name in obs.keys() if name.lower().endswith(("image", "rgb"))]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f"Cannot find RGB observation {camera!r}; available={list(obs.keys())}")


def _write_frames(array: np.ndarray, directory: Path, image_size: int | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(array):
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
        if image_size is not None and image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        image.save(directory / f"frame_{index:06d}.jpg", quality=95)


def _normalise_action_rows(
    actions: np.ndarray,
    dones: np.ndarray | None,
    observation_count: int,
    indices: Sequence[int],
) -> np.ndarray:
    if actions.ndim != 2:
        raise ValueError(f"Actions must be rank 2, got {actions.shape}")
    if actions.shape[0] < observation_count - 1:
        raise ValueError(
            f"Action count {actions.shape[0]} is shorter than required {observation_count - 1}"
        )
    # Robomimic stores one terminal action for many demonstrations.  Only
    # remove it when the source explicitly marks the final row as terminal.
    if actions.shape[0] == observation_count and dones is not None:
        if dones.shape[0] != actions.shape[0]:
            raise ValueError("dones and actions have different lengths")
        if bool(dones[-1]):
            actions = actions[:-1]
    if actions.shape[0] != observation_count - 1:
        raise ValueError(
            "Cannot align actions and observations without an explicit terminal row: "
            f"actions={actions.shape[0]}, observations={observation_count}"
        )
    selected = np.asarray(actions[:, list(indices)], dtype=np.float32)
    if not np.isfinite(selected).all():
        raise ValueError("Action values contain NaN or infinity")
    return selected


def _trajectory_names(handle: h5py.File, split: str, seed: int) -> list[str]:
    split_map = _split_names(handle, seed)
    if split not in split_map:
        raise ValueError(f"Unsupported split {split!r}; expected train or validation")
    return sorted(split_map[split])


def convert(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = 0
    action_dim: int | None = None
    selected_records: list[dict[str, Any]] = []
    source_action_indices: list[int] | None = None

    with h5py.File(source, "r") as handle:
        if "data" not in handle:
            raise ValueError(f"Expected HDF5 group data in {source}")
        names = _trajectory_names(handle, args.split, args.seed)
        if args.max_trajectories is not None:
            names = names[: args.max_trajectories]
        for name in names:
            group = handle["data"][name]
            if "actions" not in group or "obs" not in group:
                raise ValueError(f"Trajectory {name} lacks actions or obs")
            image_key = _find_image_key(group["obs"], args.camera)
            frames = np.asarray(group["obs"][image_key][...])
            if frames.ndim != 4 or frames.shape[-1] != 3:
                raise ValueError(f"RGB observations for {name} have invalid shape {frames.shape}")
            indices = _action_indices(args.action_indices, int(group["actions"].shape[1]))
            if source_action_indices is None:
                source_action_indices = indices
            elif source_action_indices != indices:
                raise ValueError("Action indices differ between trajectories")
            actions = _normalise_action_rows(
                np.asarray(group["actions"][...]),
                np.asarray(group["dones"][...]) if "dones" in group else None,
                frames.shape[0],
                indices,
            )
            if action_dim is None:
                action_dim = int(actions.shape[1])
            elif action_dim != actions.shape[1]:
                raise ValueError("Action dimensions differ between trajectories")

            trajectory_id = f"{args.environment}/{name}"
            trajectory_dir = output / "observations" / name
            action_path = output / "actions" / f"{name}.npy"
            record_path = output / ".staging" / name
            if (trajectory_dir / ".complete").is_file() and action_path.is_file():
                skipped += 1
                selected_records.append({
                    "trajectory_id": trajectory_id,
                    "split": args.split,
                    "observations": str(trajectory_dir.relative_to(output)),
                    "actions": str(action_path.relative_to(output)),
                    "metadata": {"environment": args.environment, "source_episode": name},
                })
                continue

            record_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"{name}.", dir=record_path.parent) as temp:
                temp_root = Path(temp)
                temp_frames = temp_root / "observations"
                temp_action = temp_root / "action.npy"
                _write_frames(frames, temp_frames, args.image_size)
                np.save(temp_action, actions)
                if trajectory_dir.exists():
                    shutil.rmtree(trajectory_dir)
                if action_path.exists():
                    action_path.unlink()
                trajectory_dir.parent.mkdir(parents=True, exist_ok=True)
                action_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(temp_frames), str(trajectory_dir))
                shutil.move(str(temp_action), str(action_path))
            (trajectory_dir / ".complete").write_text("complete\n", encoding="ascii")
            converted += 1
            selected_records.append({
                "trajectory_id": trajectory_id,
                "split": args.split,
                "observations": str(trajectory_dir.relative_to(output)),
                "actions": str(action_path.relative_to(output)),
                "metadata": {
                    "environment": args.environment,
                    "source_episode": name,
                    "frame_count": int(frames.shape[0]),
                    "action_dim": int(actions.shape[1]),
                    "action_relation": "action[t] maps frame[t] to frame[t+1]",
                    "image_size": int(args.image_size or frames.shape[1]),
                },
            })

    manifest = output / "trajectories.jsonl"
    records_by_id: dict[str, dict[str, Any]] = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records_by_id[str(record["trajectory_id"])] = record
    for record in selected_records:
        records_by_id[str(record["trajectory_id"])] = record
    temporary_manifest = manifest.with_suffix(".jsonl.tmp")
    with temporary_manifest.open("w", encoding="utf-8") as stream:
        for record in sorted(records_by_id.values(), key=lambda item: str(item["trajectory_id"])):
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest)
    if action_dim is None or source_action_indices is None:
        raise ValueError(f"No trajectories found for split={args.split}")
    _json_write(
        output / "action_schema.json",
        {
            "name": f"vp2_{args.environment}_true_action",
            "version": 1,
            "frame_relation": "action[t] maps frame[t] -> frame[t+1]",
            "dim": action_dim,
            "dtype": "float32",
            "fields": [
                {"name": f"component_{index}", "source_index": int(index), "dim": 1}
                for index in source_action_indices
            ],
        },
    )
    _json_write(
        output / "conversion_info.json",
        {
            "source": str(source),
            "environment": args.environment,
            "split": args.split,
            "seed": args.seed,
            "camera": args.camera,
            "image_size": args.image_size,
            "converted": converted,
            "skipped": skipped,
            "action_dim": action_dim,
        },
    )
    (output / ".complete").write_text("complete\n", encoding="ascii")
    return {"output": str(output), "split": args.split, "converted": converted, "skipped": skipped, "action_dim": action_dim}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment", choices=("robosuite", "robodesk"), required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--camera", default="agentview_shift_2_image")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--action-indices", default=None, help="Comma-separated source action indices")
    args = parser.parse_args()
    print(json.dumps(convert(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
