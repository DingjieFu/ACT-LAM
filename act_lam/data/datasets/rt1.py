"""RT-1 download, RGB/action preprocessing, and preparation plugin."""

from __future__ import annotations

import json
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from act_lam.utils.paths import tools_root
from ..prepared_dataset import assign_random_splits, write_manifest


RT1_DATASET_NAME = "fractal20220817_data"
RT1_SOURCE_URI = "gs://gresearch/robotics/fractal20220817_data/0.1.0"
RT1_LICENSE = "https://github.com/google-deepmind/open_x_embodiment"


def _frames_root(root: Path, value: str | Path | None) -> Path:
    frames_root = Path(value).expanduser() if value is not None else root / "frames" / RT1_DATASET_NAME
    try:
        frames_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("RT-1 frames_root must be inside the dataset root") from exc
    return frames_root


def _find_object_storage_command() -> str:
    """Find gsutil/gcloud, including the project-local Google Cloud SDK."""

    for command in ("gsutil", "gcloud"):
        resolved = shutil.which(command)
        if resolved:
            return resolved

    candidate_roots: list[Path] = []
    configured_root = os.environ.get("ACT_LAM_TOOLS_ROOT")
    if configured_root:
        candidate_roots.append(Path(configured_root).expanduser())
    candidate_roots.append(tools_root())

    for root in candidate_roots:
        for command in ("gsutil", "gcloud"):
            path = root / "google-cloud-sdk" / "bin" / command
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)

    raise RuntimeError(
        "RT-1 download requires gsutil or gcloud storage. Install one, or place "
        "the Google Cloud SDK under <LAM_ROOT>/tools/google-cloud-sdk."
    )


def _rt1_source_complete(source_root: Path, dataset_name: str) -> bool:
    """Check that the TFDS metadata and every declared shard are present."""

    try:
        builder_dir = _builder_path(source_root, dataset_name)
        metadata_path = builder_dir / "dataset_info.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        file_format = metadata["fileFormat"]
        split_records = metadata["splits"]
        if not isinstance(file_format, str) or not isinstance(split_records, list):
            return False

        for split_record in split_records:
            if not isinstance(split_record, MappingABC):
                return False
            split_name = split_record["name"]
            shard_lengths = split_record["shardLengths"]
            if not isinstance(split_name, str) or not isinstance(shard_lengths, list):
                return False
            expected_count = len(shard_lengths)
            if expected_count <= 0:
                return False

            pattern = re.compile(
                rf"^{re.escape(dataset_name)}-{re.escape(split_name)}\."
                rf"{re.escape(file_format)}-(\d+)-of-(\d+)$"
            )
            indices: set[int] = set()
            for path in builder_dir.iterdir():
                match = pattern.fullmatch(path.name)
                if match is None or not path.is_file() or path.stat().st_size <= 0:
                    continue
                index, declared_count = (int(value) for value in match.groups())
                if declared_count != expected_count:
                    return False
                indices.add(index)

            if indices != set(range(expected_count)):
                return False
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return False
    return True


def download_rt1(
    data_root: str | Path,
    *,
    accept_license: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Download the RT-1 TFDS builder without extracting RGB/action records."""

    del workers
    if not accept_license:
        raise PermissionError(
            f"Review the RT-1 dataset license at {RT1_LICENSE} and pass --accept-license"
        )
    dataset_root = Path(data_root).expanduser() / "rt1"
    source_root = dataset_root / ".source" / RT1_DATASET_NAME
    builder_marker = source_root / "0.1.0" / "dataset_info.json"
    if builder_marker.is_file() and _rt1_source_complete(source_root, RT1_DATASET_NAME):
        return {
            "dataset": "rt1",
            "root": str(dataset_root),
            "status": "source_ready",
            "reason": "TFDS builder already exists",
        }

    source_root.mkdir(parents=True, exist_ok=True)
    command = _find_object_storage_command()
    if Path(command).name == "gsutil":
        download_command = [
            command,
            "-m",
            "cp",
            "-r",
            RT1_SOURCE_URI,
            str(source_root),
        ]
    else:
        download_command = [
            command,
            "storage",
            "cp",
            "--recursive",
            RT1_SOURCE_URI,
            str(source_root),
        ]
    subprocess.run(download_command, check=True)
    if not builder_marker.is_file():
        raise RuntimeError(f"RT-1 source download completed without {builder_marker}")
    return {
        "dataset": "rt1",
        "root": str(dataset_root),
        "status": "source_ready",
        "source_root": str(source_root),
    }


_FRAME_NUMBER = re.compile(r"\d+")


@dataclass(frozen=True)
class RT1Episode:
    episode_id: str
    frame_dir: Path
    frame_count: int
    action_file: Path


def _episode_number(path: Path) -> tuple[int, str]:
    matches = _FRAME_NUMBER.findall(path.name)
    return (int(matches[-1]) if matches else -1, path.name)


def discover_rt1_episodes(frame_root: str | Path) -> list[RT1Episode]:
    root = Path(frame_root)
    if not root.is_dir():
        raise FileNotFoundError(f"RT-1 frames directory does not exist: {root}")
    episodes: list[RT1Episode] = []
    for frame_dir in sorted(
        (path for path in root.iterdir() if path.is_dir()), key=_episode_number
    ):
        metadata_path = frame_dir / "metadata.json"
        action_file = frame_dir / "actions.npy"
        if not (frame_dir / ".complete").is_file() or not metadata_path.is_file() or not action_file.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            frame_count = int(metadata["frame_count"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if frame_count <= 0:
            continue
        episodes.append(
            RT1Episode(
                episode_id=frame_dir.name,
                frame_dir=frame_dir,
                frame_count=frame_count,
                action_file=action_file,
            )
        )
    return episodes


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _flatten_action(
    value: Any,
    *,
    path: str = "action",
    schema: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    schema = schema if schema is not None else []
    pieces: list[np.ndarray] = []
    if isinstance(value, MappingABC):
        for key in sorted(value):
            pieces.append(
                _flatten_action(value[key], path=f"{path}.{key}", schema=schema)
            )
        return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.float32)

    array = _to_numpy(value)
    if not (
        np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        schema.append(
            {
                "path": path,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "ignored": True,
            }
        )
        return np.empty(0, dtype=np.float32)
    flat = array.astype(np.float32, copy=False).reshape(-1)
    schema.append(
        {
            "path": path,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "size": int(flat.size),
        }
    )
    return flat


def _canonical_action_schema(raw_fields: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize source action fields to the float32 representation on disk."""

    canonical: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for raw_field in raw_fields:
        path = raw_field.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError(f"Action schema field has an invalid path: {raw_field!r}")
        if path in seen_paths:
            raise ValueError(f"Action schema contains duplicate path: {path}")
        seen_paths.add(path)

        if bool(raw_field.get("ignored", False)):
            canonical.append({"path": path, "ignored": True})
            continue

        try:
            size = int(raw_field["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Numeric action schema field has no valid size: {raw_field!r}"
            ) from exc
        if size < 0:
            raise ValueError(
                f"Numeric action schema field has a negative size: {raw_field!r}"
            )
        canonical.append(
            {
                "path": path,
                "size": size,
                "storage_dtype": "float32",
                "ignored": False,
            }
        )
    return sorted(canonical, key=lambda field: field["path"])


def _action_schema_hash(fields: Sequence[Mapping[str, Any]]) -> str:
    """Return the portable identifier of one canonical action schema."""

    encoded = json.dumps(
        list(fields), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _image_uint8(value: Any) -> np.ndarray:
    image = _to_numpy(value)
    if image.ndim != 3 or image.shape[-1] not in {1, 3, 4}:
        raise ValueError(f"Expected HWC image, got shape {image.shape}")
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(image)) <= 1.0 else 1.0
        image = image * scale
    return np.clip(image, 0, 255).round().astype(np.uint8)


def _builder_path(source_root: Path, dataset_name: str) -> Path:
    candidates = [
        source_root / dataset_name / "0.1.0",
        source_root / "0.1.0",
        source_root / dataset_name,
        source_root,
    ]
    for candidate in candidates:
        if (candidate / "dataset_info.json").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find an RT-1 TFDS builder directory. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _schema_request(
    dataset_name: str,
    camera_key: str,
    splits: Sequence[str],
    max_episodes: int | None,
) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "camera_key": camera_key,
        "splits": list(splits),
        "max_episodes": max_episodes,
    }


def _read_canonical_schema(
    path: Path, *, expected: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Load and validate the single schema shared by all preprocessing shards."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read canonical action schema: {path}") from exc
    if not isinstance(payload, MappingABC):
        raise ValueError(f"Canonical action schema must be a JSON object: {path}")

    fields = payload.get("fields")
    if not isinstance(fields, list):
        raise ValueError(f"Canonical action schema has no fields list: {path}")
    canonical_fields = _canonical_action_schema(fields)
    if fields != canonical_fields:
        raise ValueError(f"Canonical action schema fields are not normalized: {path}")
    schema_hash = payload.get("schema_hash")
    expected_hash = _action_schema_hash(canonical_fields)
    if not isinstance(schema_hash, str) or schema_hash != expected_hash:
        raise ValueError(f"Canonical action schema hash is invalid: {path}")

    for key in ("dataset", "camera_key", "splits", "max_episodes", "canonical_source"):
        if key not in payload:
            raise ValueError(f"Canonical action schema is missing {key!r}: {path}")
    if not isinstance(payload["splits"], list) or not all(
        isinstance(split, str) for split in payload["splits"]
    ):
        raise ValueError(f"Canonical action schema splits are invalid: {path}")
    if not isinstance(payload["canonical_source"], MappingABC):
        raise ValueError(f"Canonical action schema source is invalid: {path}")

    result = dict(payload)
    result["fields"] = canonical_fields
    if expected is not None:
        mismatches = {
            key: {"expected": value, "found": result.get(key)}
            for key, value in expected.items()
            if result.get(key) != value
        }
        if mismatches:
            raise ValueError(
                "Existing canonical action schema is incompatible with this run: "
                + json.dumps(mismatches, sort_keys=True)
            )
    return result


def _iter_selected_episodes(
    builder: Any, *, splits: Sequence[str], max_episodes: int | None
) -> Any:
    """Yield the exact global episode order used by preflight and shards."""

    global_episode_index = 0
    for split in splits:
        dataset = builder.as_dataset(split=split)
        for source_episode_index, episode in enumerate(dataset):
            if max_episodes is not None and global_episode_index >= max_episodes:
                return
            yield global_episode_index, split, source_episode_index, episode
            global_episode_index += 1


def _inspect_rt1_episode(
    episode: Any, *, camera_key: str, validate_images: bool = False
) -> tuple[list[Any], list[np.ndarray], list[dict[str, Any]]]:
    """Return one episode's RGB values, float32 action rows, and schema."""

    steps = list(episode["steps"])
    if not steps:
        raise ValueError("episode has no steps")
    images = [step["observation"][camera_key] for step in steps]
    action_rows: list[np.ndarray] = []
    episode_schema: list[dict[str, Any]] | None = None
    for step in steps:
        raw_step_schema: list[dict[str, Any]] = []
        action_rows.append(_flatten_action(step["action"], schema=raw_step_schema))
        step_schema = _canonical_action_schema(raw_step_schema)
        if episode_schema is None:
            episode_schema = step_schema
        elif step_schema != episode_schema:
            raise ValueError("action schema changed within episode")
    if not images or any(row.size == 0 for row in action_rows):
        raise ValueError("episode has no RGB frames or numeric actions")
    action_dim = action_rows[0].size
    if any(row.size != action_dim for row in action_rows):
        raise ValueError("action dimensions vary within episode")
    if validate_images:
        for image in images:
            _image_uint8(image)
    assert episode_schema is not None
    return images, action_rows, episode_schema


def _ensure_canonical_action_schema(
    output_root: Path,
    *,
    builder: Any,
    dataset_name: str,
    camera_key: str,
    splits: Sequence[str],
    max_episodes: int | None,
) -> dict[str, Any]:
    """Create exactly one canonical schema before any shard writes output."""

    schema_path = output_root / "action_schema.json"
    lock_path = output_root / ".action-schema.lock"
    expected = _schema_request(dataset_name, camera_key, splits, max_episodes)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if schema_path.is_file():
            return _read_canonical_schema(schema_path, expected=expected)

        for global_index, split, source_index, episode in _iter_selected_episodes(
            builder, splits=splits, max_episodes=max_episodes
        ):
            try:
                _, _, fields = _inspect_rt1_episode(
                    episode, camera_key=camera_key, validate_images=True
                )
            except Exception as exc:
                print(
                    f"WARNING: canonical schema preflight skipped RT-1 {split} "
                    f"episode {source_index}: {exc}",
                    file=sys.stderr,
                )
                continue
            payload = {
                **expected,
                "schema_hash": _action_schema_hash(fields),
                "fields": fields,
                "canonical_source": {
                    "split": split,
                    "source_episode_index": source_index,
                    "global_episode_index": global_index,
                },
            }
            _write_json_atomic(schema_path, payload)
            return payload

    raise RuntimeError(
        "Could not find an RT-1 episode with valid RGB frames and numeric actions "
        "for canonical action-schema preflight"
    )


def validate_rt1_episode(
    path: str | Path, *, expected_schema_hash: str | None = None
) -> bool:
    """Validate one RT-1 episode before allowing it to be skipped or merged."""

    episode = Path(path)
    metadata_path = episode / "metadata.json"
    actions_path = episode / "actions.npy"
    if not (episode / ".complete").is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_frames = int(metadata["source_frame_count"])
        extracted_frames = int(metadata["extracted_frame_count"])
        expected_actions = int(metadata["action_count"])
        expected_action_dim = int(metadata["action_dim"])
        if expected_schema_hash is not None and metadata.get("action_schema_hash") != expected_schema_hash:
            return False
        if expected_frames <= 0 or extracted_frames != expected_frames:
            return False
        frame_files = sorted(
            episode.glob("frame_*.png"),
            key=lambda item: int(re.findall(r"\d+", item.stem)[-1]),
        )
        expected_names = [f"frame_{index:06d}.png" for index in range(expected_frames)]
        if [item.name for item in frame_files] != expected_names:
            return False
        if any(item.stat().st_size <= 0 for item in frame_files):
            return False
        actions = np.load(actions_path, mmap_mode="r", allow_pickle=False)
        if actions.ndim != 2 or actions.shape != (expected_actions, expected_action_dim):
            return False
    except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError):
        return False
    return True


def _finalize_rt1(output_root: Path, *, num_shards: int) -> dict[str, Any]:
    lock_path = output_root / ".prepare-finalize.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        schema_path = output_root / "action_schema.json"
        if not schema_path.is_file():
            return {"status": "partial", "missing_schema": str(schema_path)}
        canonical_schema = _read_canonical_schema(schema_path)
        part_paths = [
            output_root / f"manifest.part-{shard:04d}.json"
            for shard in range(num_shards)
        ]
        if not all(path.is_file() for path in part_paths):
            return {
                "status": "partial",
                "missing_shards": [str(path) for path in part_paths if not path.is_file()],
            }

        parts = [json.loads(path.read_text(encoding="utf-8")) for path in part_paths]
        expected = _schema_request(
            canonical_schema["dataset"],
            canonical_schema["camera_key"],
            canonical_schema["splits"],
            canonical_schema["max_episodes"],
        )
        schema_hash = canonical_schema["schema_hash"]
        fields = canonical_schema["fields"]
        records: list[dict[str, Any]] = []
        mismatch_records: list[dict[str, Any]] = []
        skipped_episodes = 0
        for shard_index, part in enumerate(parts):
            if not isinstance(part, MappingABC):
                raise ValueError(f"RT-1 manifest part {shard_index} is not a JSON object")
            for key, value in expected.items():
                if part.get(key) != value:
                    raise ValueError(
                        f"RT-1 manifest part {shard_index} has incompatible {key!r}: "
                        f"expected={value!r}, found={part.get(key)!r}"
                    )
            if part.get("shard_index") != shard_index or part.get("num_shards") != num_shards:
                raise ValueError(f"RT-1 manifest part {shard_index} has incompatible sharding")
            if part.get("schema_hash") != schema_hash or part.get("schema") != fields:
                raise ValueError(
                    f"RT-1 manifest part {shard_index} does not use the canonical action schema"
                )
            part_records = part.get("episodes")
            if not isinstance(part_records, list):
                raise ValueError(f"RT-1 manifest part {shard_index} has invalid episodes")
            for record in part_records:
                if not isinstance(record, MappingABC) or not isinstance(record.get("episode_id"), str):
                    raise ValueError(f"RT-1 manifest part {shard_index} has invalid episode metadata")
                episode_path = output_root / record["episode_id"]
                if not validate_rt1_episode(episode_path, expected_schema_hash=schema_hash):
                    raise ValueError(
                        f"RT-1 episode failed validation against canonical schema: {episode_path}"
                    )
                records.append(dict(record))
            part_mismatches = part.get("schema_mismatch_episodes", [])
            if not isinstance(part_mismatches, list):
                raise ValueError(
                    f"RT-1 manifest part {shard_index} has invalid schema mismatch records"
                )
            mismatch_records.extend(part_mismatches)
            try:
                skipped_episodes += int(part.get("skipped_episodes", 0))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"RT-1 manifest part {shard_index} has invalid skipped episode count"
                ) from exc
        if not records:
            raise RuntimeError("No RT-1 episodes were converted")
        records.sort(key=lambda record: record["episode_id"])
        manifest = {
            **expected,
            "episodes": records,
            "skipped_episodes": skipped_episodes,
            "schema_mismatch_episodes": mismatch_records,
            "schema_hash": schema_hash,
            "complete": expected["max_episodes"] is None,
            "num_shards": num_shards,
        }
        _write_json_atomic(output_root / "manifest.json", manifest)
        if expected["max_episodes"] is None:
            temporary = output_root / ".complete.tmp"
            temporary.write_text("ok\n", encoding="ascii")
            os.replace(temporary, output_root / ".complete")
        return {"status": "prepared", "manifest": str(output_root / "manifest.json")}


def prepare_rt1(
    source_root: str | Path,
    output_root: str | Path,
    *,
    dataset_name: str = RT1_DATASET_NAME,
    splits: Sequence[str] = ("train",),
    camera_key: str = "image",
    max_episodes: int | None = None,
    overwrite: bool = False,
    shard_index: int = 0,
    num_shards: int = 1,
    workers: int = 1,
) -> dict[str, Any]:
    """Prepare one deterministic RT-1 shard; run shards in separate processes if needed."""

    del workers
    import imageio.v3 as imageio
    import tensorflow_datasets as tfds

    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided")
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")

    source_root = Path(source_root)
    output_root = Path(output_root)
    builder_dir = _builder_path(source_root, dataset_name)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    complete_marker = output_root / ".complete"
    if complete_marker.is_file() and manifest_path.is_file() and not overwrite:
        return {"status": "skipped", "output_root": str(output_root), "manifest": str(manifest_path)}

    builder = tfds.builder_from_directory(builder_dir=str(builder_dir))
    observation_features = builder.info.features["steps"]["observation"]
    if camera_key not in observation_features:
        available = sorted(observation_features.keys())
        raise KeyError(f"Camera key {camera_key!r} is unavailable; choices={available}")

    if overwrite and num_shards != 1:
        raise ValueError("overwrite is only safe for a single preprocessing shard")
    if overwrite:
        for path in output_root.glob("video_*"):
            shutil.rmtree(path)
        complete_marker.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        (output_root / "action_schema.json").unlink(missing_ok=True)
        (output_root / "manifest.part-0000.json").unlink(missing_ok=True)
        (output_root / "action_schema.part-0000.json").unlink(missing_ok=True)

    canonical_schema = _ensure_canonical_action_schema(
        output_root,
        builder=builder,
        dataset_name=dataset_name,
        camera_key=camera_key,
        splits=splits,
        max_episodes=max_episodes,
    )
    schema = canonical_schema["fields"]
    schema_hash = canonical_schema["schema_hash"]
    records: list[dict[str, Any]] = []
    schema_mismatch_records: list[dict[str, Any]] = []
    part_schema_path = output_root / f"action_schema.part-{shard_index:04d}.json"
    skipped = 0
    for current_index, split, source_episode_index, episode in _iter_selected_episodes(
        builder, splits=splits, max_episodes=max_episodes
    ):
        if current_index % num_shards != shard_index:
            continue

        episode_id = f"video_{split}_{source_episode_index:08d}"
        episode_dir = output_root / episode_id
        if not overwrite and episode_dir.exists():
            if validate_rt1_episode(episode_dir, expected_schema_hash=schema_hash):
                try:
                    records.append(
                        json.loads((episode_dir / "metadata.json").read_text(encoding="utf-8"))
                    )
                    continue
                except (OSError, json.JSONDecodeError):
                    pass
            shutil.rmtree(episode_dir, ignore_errors=True)
        temporary: Path | None = None
        try:
            images, action_rows, episode_schema = _inspect_rt1_episode(
                episode, camera_key=camera_key
            )
            episode_schema_hash = _action_schema_hash(episode_schema)
            if episode_schema_hash != schema_hash:
                skipped += 1
                mismatch = {
                    "reason": "action_schema_mismatch",
                    "episode_id": episode_id,
                "sequence_id": episode_id,
                    "source_split": split,
                    "source_episode_index": source_episode_index,
                    "schema_hash": episode_schema_hash,
                    "expected_schema_hash": schema_hash,
                }
                schema_mismatch_records.append(mismatch)
                print(
                    f"WARNING: skipping RT-1 {split} episode {source_episode_index}: "
                    "action schema does not match the canonical schema",
                    file=sys.stderr,
                )
                continue
            action_dim = action_rows[0].size

            temporary = output_root / f".{episode_id}.tmp-{os.getpid()}"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True, exist_ok=True)
            for frame_index, image in enumerate(images):
                imageio.imwrite(
                    temporary / f"frame_{frame_index:06d}.png",
                    _image_uint8(image),
                )
            np.save(temporary / "actions.npy", np.stack(action_rows[:-1]).astype(np.float32))
            metadata = {
                "episode_id": episode_id,
                "sequence_id": episode_id,
                "source_split": split,
                "source_episode_index": source_episode_index,
                "camera_key": camera_key,
                "frame_count": len(images),
                "source_frame_count": len(images),
                "extracted_frame_count": len(images),
                "action_count": len(action_rows) - 1,
                "action_dim": int(action_dim),
                "action_schema_hash": schema_hash,
                "source_builder": str(builder_dir),
                "status": "complete",
            }
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
            )
            (temporary / ".complete").write_text("ok\n", encoding="ascii")
            shutil.rmtree(episode_dir, ignore_errors=True)
            os.replace(temporary, episode_dir)
            records.append(metadata)
        except Exception as exc:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
            skipped += 1
            print(
                f"WARNING: skipping RT-1 {split} episode {source_episode_index}: {exc}",
                file=sys.stderr,
            )

    if not records and num_shards == 1:
        raise RuntimeError("No RT-1 episodes were converted")
    part = {
        **_schema_request(dataset_name, camera_key, splits, max_episodes),
        "episodes": records,
        "skipped_episodes": skipped,
        "schema_mismatch_episodes": schema_mismatch_records,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "schema": schema,
        "schema_hash": schema_hash,
    }
    _write_json_atomic(output_root / f"manifest.part-{shard_index:04d}.json", part)
    _write_json_atomic(
        part_schema_path,
        {
            **_schema_request(dataset_name, camera_key, splits, max_episodes),
            "schema_hash": schema_hash,
            "fields": schema,
        },
    )
    finalized = _finalize_rt1(output_root, num_shards=num_shards)
    return {"status": "prepared", "episodes": len(records), "finalization": finalized}


def load_action_schema(frame_root: str | Path) -> Mapping[str, Any] | None:
    path = Path(frame_root) / "action_schema.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, Mapping):
        raise ValueError(f"RT-1 action schema must be a JSON object: {path}")
    return value


def finalize_rt1_manifest(
    dataset_root: str | Path,
    *,
    frames_root: str | Path | None = None,
    seq_len: int = 16,
    frame_skip: int = 1,
    val_ratio: float = 0.1,
    seed: int = 42,
    sample_downsample_rate: int = 1,
) -> dict[str, Any]:
    """Create a folder-level manifest from already prepared RT-1 episodes."""

    del seq_len, frame_skip
    if sample_downsample_rate <= 0:
        raise ValueError("sample_downsample_rate must be positive")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    root = Path(dataset_root).expanduser()
    frame_root = _frames_root(root, frames_root)
    episodes = discover_rt1_episodes(frame_root)[::sample_downsample_rate]
    if not episodes:
        raise ValueError(f"No usable RT-1 episodes found in {frame_root}")
    if val_ratio == 0.0:
        split_groups = {"train": episodes}
    else:
        split_groups = assign_random_splits(
            episodes,
            {"train": 1.0 - val_ratio, "validation": val_ratio},
            seed=seed,
        )

    records: list[dict[str, Any]] = []
    for split, selected in split_groups.items():
        records.extend(
            {
                "folder": episode.frame_dir.relative_to(root).as_posix(),
                "split": split,
                "frame_count": int(episode.frame_count),
            }
            for episode in selected
        )
    if not records:
        raise ValueError("No usable RT-1 episodes remain after finalization")
    manifest = write_manifest(
        root,
        records,
        dataset_info={
            "dataset": "rt1",
            "available_splits": sorted({record["split"] for record in records}),
            "split_strategy": "episode_random" if val_ratio else "none",
            "seed": seed,
            "val_ratio": val_ratio,
            "manifest_kind": "folder",
            "action_storage": "transition",
        },
    )
    return {
        "dataset": "rt1",
        "status": "finalized",
        "manifest": str(manifest),
        "records": len(records),
    }


class _RT1Plugin:
    name = "rt1"
    aliases: tuple[str, ...] = ()
    window_sampler_factory = None

    def download(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return download_rt1(
            data_root,
            accept_license=bool(kwargs.get("accept_license", True)),
            workers=int(kwargs.get("workers", 1)),
        )

    def extract(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        dataset_root = Path(data_root).expanduser() / "rt1"
        return prepare_rt1(
            dataset_root / ".source" / "fractal20220817_data",
            _frames_root(dataset_root, kwargs.get("frames_root")),
            dataset_name="fractal20220817_data",
            workers=int(kwargs.get("workers", 1)),
            max_episodes=kwargs.get("max_episodes"),
            camera_key=str(kwargs.get("camera_key", "image")),
            splits=tuple(kwargs.get("splits", ("train",))),
            shard_index=int(kwargs.get("shard_index", 0)),
            num_shards=int(kwargs.get("num_shards", 1)),
            overwrite=bool(kwargs.get("overwrite", False)),
        )

    def finalize(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return finalize_rt1_manifest(
            Path(data_root) / "rt1",
            frames_root=kwargs.get("frames_root"),
            seq_len=int(kwargs.get("seq_len", 16)),
            frame_skip=int(kwargs.get("frame_skip", 1)),
            val_ratio=float(kwargs.get("val_ratio", 0.1)),
            seed=int(kwargs.get("seed", 42)),
            sample_downsample_rate=int(kwargs.get("sample_downsample_rate", 1)),
        )

    def validate(self, data_root: str | Path, **_: Any) -> Mapping[str, Any]:
        from ..prepared_dataset import read_manifest

        records = read_manifest(Path(data_root) / "rt1", check_files=True)
        return {"dataset": self.name, "status": "ready", "records": len(records)}


RT1_PLUGIN = _RT1Plugin()
PLUGIN = RT1_PLUGIN
