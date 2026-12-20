"""LoopNav preparation and deterministic run-level/window dataset loader."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image

from ..prepared_dataset import (
    WindowSampler,
    WindowSelection,
    WindowSpec,
    assign_random_splits,
    folder_context,
    list_frame_files,
    normalize_split,
    read_manifest,
    write_manifest,
)


ACTION_SCHEMA = "loopnav_forward_jump_camera_v1"
EXTRACTION_MARKER = "loopnav-source-v3"

LOOPNAV_HF_BASE_URL = "https://huggingface.co/datasets/kevinLian/LoopNav/resolve/main"
LOOPNAV_SUBSET_FILES = tuple(
    f"{trajectory}/{kind}_village_{instance}.tar"
    for trajectory in ("ABA", "ABCA")
    for kind in ("desert", "plains", "savanna", "snowy", "taiga", "zombie")
    for instance in (1, 2)
) + tuple(
    f"data_sup/{trajectory}/{area}.tar"
    for trajectory in ("ABA", "ABCA")
    for area in ("forest", "river", "stony_shore", "end_city")
)
ALLOWED_BIOMES = ("forest", "river", "stony_shore", "stony shore", "end_city", "end city")


def _root(data_root: str | Path) -> Path:
    return Path(data_root).expanduser() / "loopnav"


def _frames_root(root: Path, value: str | Path | None) -> Path:
    frames_root = Path(value).expanduser() if value is not None else root / "frames"
    try:
        frames_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("LoopNav frames_root must be inside the dataset root") from exc
    return frames_root


def _stage_source(root: Path, source_dir: str | Path | None, source_url: str | None) -> Path:
    source = root / "source"
    if source.is_dir() and any(source.iterdir()):
        return source
    root.mkdir(parents=True, exist_ok=True)
    if source_dir:
        candidate = Path(source_dir).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"LoopNav source does not exist: {candidate}")
        if candidate.is_dir():
            source.symlink_to(candidate, target_is_directory=True)
            return source
        archive = root / ".source" / candidate.name
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, archive)
        shutil.unpack_archive(str(archive), str(source))
        return source
    if source_url:
        archive_name = Path(urllib.parse.urlparse(source_url).path).name or "loopnav-download.tar"
        archive = root / ".source" / archive_name
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(source_url, archive)
        shutil.unpack_archive(str(archive), str(source))
        return source
    raise FileNotFoundError(f"LoopNav source is missing at {source}")


def _archive_namespace(archive: Path) -> tuple[str, str]:
    """Return ``(trajectory, scene)`` from a LoopNav subset archive path."""

    archive_without_suffix = archive.with_suffix("")
    parts = list(archive_without_suffix.parts)
    try:
        relative = parts[parts.index("loopnav_subset") + 1 :]
    except ValueError:
        relative = parts[-2:]
    if relative and relative[0] == "data_sup":
        relative = relative[1:]
    if len(relative) < 2:
        raise ValueError(f"Invalid LoopNav archive path: {archive}")
    return relative[0], relative[-1]


def _discover_runs(root: Path) -> list[Path]:
    """Discover LoopNav videos with their sidecar action metadata."""

    candidates = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".avi"
        and path.with_suffix(".json").is_file()
    )
    # The repaired layout has trajectory/scene/path-length/run-id/file levels.
    # Prefer it when a legacy flat extraction is still present beside it.
    structured = [
        path for path in candidates if len(path.relative_to(root).parts) >= 5
    ]
    return structured or candidates


def _select_dila_subset(runs: list[Path]) -> list[Path]:
    recognized = [
        path
        for path in runs
        if any(
            token in str(path).lower().replace("-", "_")
            for token in ALLOWED_BIOMES
        )
        or "village" in str(path).lower()
    ]
    if not recognized:
        return runs
    return sorted(set(recognized))


def _action(value: Any) -> list[float]:
    if not isinstance(value, Mapping):
        raise ValueError("LoopNav action must be a mapping")
    missing = [key for key in ("forward", "jump", "camera") if key not in value]
    if missing:
        raise ValueError(f"LoopNav action is missing fields: {missing}")

    binary: list[float] = []
    for key in ("forward", "jump"):
        item = value[key]
        if isinstance(item, bool):
            binary.append(float(item))
        elif isinstance(item, (int, float)) and math.isfinite(float(item)) and float(item) in {0.0, 1.0}:
            binary.append(float(item))
        else:
            raise ValueError(f"LoopNav action field {key!r} must be boolean or 0/1")

    camera = value["camera"]
    if not isinstance(camera, (list, tuple)) or len(camera) < 2:
        raise ValueError("LoopNav action camera must contain two numeric values")
    try:
        camera_values = [float(camera[0]), float(camera[1])]
    except (TypeError, ValueError) as exc:
        raise ValueError("LoopNav action camera must contain two numeric values") from exc
    if not all(math.isfinite(item) for item in camera_values):
        raise ValueError("LoopNav action camera contains a non-finite value")
    return binary + camera_values



def _loopnav_file_url(relative_path: str) -> str:
    encoded = urllib.parse.quote(relative_path, safe="/")
    return f"{LOOPNAV_HF_BASE_URL}/{encoded}?download=true"


def _aria2c_path() -> str:
    configured = os.environ.get("ACT_LAM_ARIA2C")
    sibling = Path(os.sys.executable).with_name("aria2c")
    candidate = configured or (str(sibling) if sibling.is_file() else "aria2c")
    resolved = shutil.which(candidate)
    if resolved is None:
        raise RuntimeError(
            "aria2c is required for LoopNav downloads; install it in the active "
            "environment or set ACT_LAM_ARIA2C to its executable path"
        )
    return resolved


def _download_loopnav_archive(url: str, archive: Path, *, connections: int) -> bool:
    marker = archive.with_name(f"{archive.name}.complete")
    if marker.is_file() and archive.is_file():
        return False
    archive.parent.mkdir(parents=True, exist_ok=True)
    connection_count = max(int(connections), 1)
    command = [
        _aria2c_path(),
        "--continue=true",
        "--allow-overwrite=false",
        "--auto-file-renaming=false",
        "--max-connection-per-server",
        str(connection_count),
        "--split",
        str(connection_count),
        "--min-split-size",
        "1M",
        "--file-allocation",
        "none",
        "--dir",
        str(archive.parent),
        "--out",
        archive.name,
        url,
    ]
    subprocess.run(command, check=True)
    marker.write_text("complete\n", encoding="ascii")
    return True


def _extract_loopnav_archive(archive: Path, source: Path) -> bool:
    marker = archive.with_name(f"{archive.name}.extracted")
    trajectory, scene = _archive_namespace(archive)
    destination = source / trajectory / scene
    marker_value = marker.read_text(encoding="ascii").strip() if marker.is_file() else ""
    if (
        marker_value == EXTRACTION_MARKER
        and archive.is_file()
        and destination.is_dir()
        and any(destination.iterdir())
    ):
        return False
    source.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = source / f".{trajectory}__{scene}.tmp-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        shutil.unpack_archive(str(archive), str(temporary))
        for video in sorted(temporary.rglob("*.avi")):
            sidecar = video.with_suffix(".json")
            if not sidecar.is_file():
                raise FileNotFoundError(
                    f"LoopNav video sidecar is missing: {sidecar}"
                )
            path_length = video.parent.name
            run_id = video.stem
            organized = temporary / trajectory / scene
            run_directory = organized / path_length / run_id
            run_directory.mkdir(parents=True, exist_ok=True)
            shutil.move(str(video), run_directory / video.name)
            shutil.move(str(sidecar), run_directory / sidecar.name)
        # The archive payload has been reorganized into the public source tree.
        organized = temporary / trajectory / scene
        if destination.exists():
            shutil.rmtree(destination)
        if organized.is_dir():
            organized.replace(destination)
        else:
            raise RuntimeError(f"LoopNav archive produced no videos: {archive}")
        shutil.rmtree(temporary, ignore_errors=True)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    marker.write_text(f"{EXTRACTION_MARKER}\n", encoding="ascii")
    return True


def _download_dila_subset(root: Path, *, connections: int) -> dict[str, Any]:
    source = root / "source"
    archive_root = root / ".source" / "loopnav_subset"
    downloaded = 0
    extracted = 0
    for relative_path in LOOPNAV_SUBSET_FILES:
        archive = archive_root / relative_path
        if _download_loopnav_archive(
            _loopnav_file_url(relative_path), archive, connections=connections
        ):
            downloaded += 1
        if _extract_loopnav_archive(archive, source):
            extracted += 1
    (archive_root / ".complete").write_text("complete\n", encoding="ascii")
    return {
        "dataset": "loopnav",
        "root": str(root),
        "status": "source_ready",
        "archives": len(LOOPNAV_SUBSET_FILES),
        "downloaded": downloaded,
        "extracted": extracted,
    }
def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)



def download_loopnav(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    source_dir = kwargs.get("source_dir")
    source_url = kwargs.get("source_url")
    if source_dir or source_url:
        _stage_source(root, source_dir, source_url)
        return {"dataset": "loopnav", "root": str(root), "status": "source_ready"}
    source = root / "source"
    if source.is_dir() and any(source.iterdir()):
        return {"dataset": "loopnav", "root": str(root), "status": "source_ready"}
    return _download_dila_subset(
        root, connections=int(kwargs.get("workers", 16))
    )


def _extract_video_frames(video: Path, destination: Path) -> int:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open LoopNav video: {video}")
    count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb).save(
                destination / f"frame_{count:06d}.jpg", quality=95
            )
            count += 1
    finally:
        capture.release()
    if count == 0:
        raise ValueError(f"LoopNav video contains no decodable frames: {video}")
    return count


def _read_sidecar(path: Path) -> list[Mapping[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"LoopNav sidecar must be a list: {path}")
    return value


def _run_layout(source_run: Path, source: Path) -> tuple[Path, str, str, str, str, str]:
    """Return the source-relative run path and its semantic components."""

    run_relative = source_run.parent.relative_to(source)
    parts = run_relative.parts
    if len(parts) < 4:
        raise ValueError(
            "LoopNav run must be nested as pattern/scene/path_length/run_id: "
            f"{run_relative}"
        )
    pattern, scene, path_length = parts[:3]
    source_run_id = parts[-1]
    run_id = "__".join(parts)
    return run_relative, run_id, pattern, scene, path_length, source_run_id


def extract_loopnav(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    source = _stage_source(root, kwargs.get("source_dir"), kwargs.get("source_url"))
    archive_root = root / ".source" / "loopnav_subset"
    if archive_root.is_dir():
        for relative_path in LOOPNAV_SUBSET_FILES:
            archive = archive_root / relative_path
            if archive.is_file():
                _extract_loopnav_archive(archive, source)
    frame_root = _frames_root(root, kwargs.get("frames_root"))
    frame_root.mkdir(parents=True, exist_ok=True)
    runs = _select_dila_subset(_discover_runs(source))
    extracted = 0
    skipped: list[dict[str, Any]] = []
    for source_run in runs:
        run_relative, run_id, pattern, scene, path_length, source_run_id = _run_layout(
            source_run, source
        )
        destination = frame_root / run_relative
        metadata_path = source_run.with_suffix(".json")
        try:
            meta_value = _read_sidecar(metadata_path)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            skipped.append({"run_id": run_id, "reason": "invalid_sidecar", "error": str(exc)})
            shutil.rmtree(destination, ignore_errors=True)
            continue
        try:
            actions = np.asarray([_action(item) for item in meta_value], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            skipped.append({"run_id": run_id, "reason": "invalid_action", "error": str(exc)})
            shutil.rmtree(destination, ignore_errors=True)
            continue
        if (destination / ".complete").is_file() and not kwargs.get("overwrite", False):
            try:
                existing_metadata = json.loads(
                    (destination / "metadata.json").read_text(encoding="utf-8")
                )
                existing_frame_count = int(existing_metadata["frame_count"])
            except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
                existing_frame_count = -1
            if existing_frame_count == len(meta_value):
                extracted += 1
                continue
            shutil.rmtree(destination, ignore_errors=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.parent / f".{destination.name}.tmp-{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        frame_count = _extract_video_frames(source_run, temporary)
        if len(meta_value) != frame_count:
            skipped.append(
                {
                    "run_id": run_id,
                    "reason": "sidecar_frame_count_mismatch",
                    "metadata_count": len(meta_value),
                    "frame_count": frame_count,
                }
            )
            shutil.rmtree(temporary, ignore_errors=True)
            continue
        _write_json(temporary / "metadata.json", {
            "dataset": "loopnav", "run_id": run_id, "video_id": run_id,
            "pattern": pattern, "scene": scene, "path_length": path_length,
            "source_run_id": source_run_id,
            "frame_count": frame_count,
            "action_count": int(actions.shape[0] - 1), "action_schema_hash": ACTION_SCHEMA,
            "source_path": source_run.relative_to(source).as_posix(),
            "frames_metadata": meta_value,
        })
        np.save(temporary / "actions.npy", actions[:-1])
        (temporary / ".complete").write_text("complete\n", encoding="ascii")
        if destination.exists():
            shutil.rmtree(destination)
        temporary.replace(destination)
        extracted += 1
    return {
        "dataset": "loopnav",
        "status": "extracted",
        "runs": extracted,
        "skipped": skipped,
    }


def finalize_loopnav(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    seed = int(kwargs.get("seed", 42))
    split_ratio = float(kwargs.get("split_ratio", 0.8))
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("LoopNav split_ratio must be between 0 and 1")
    frames_root = _frames_root(root, kwargs.get("frames_root"))
    runs = sorted(
        {
            marker.parent
            for marker in frames_root.rglob(".complete")
            if marker.is_file()
        }
    )
    if not runs:
        raise ValueError("No complete LoopNav runs are available")
    split_groups = assign_random_splits(runs, {"train": split_ratio, "validation": 1.0 - split_ratio}, seed=seed)
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    source_root = root / "source"
    for split, values in split_groups.items():
        for path in values:
            metadata_path = path / "metadata.json"
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                frame_count = int(metadata["frame_count"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                skipped.append({"folder": path.relative_to(root).as_posix(), "reason": "invalid_metadata", "error": str(exc)})
                continue
            actions_path = path / "actions.npy"
            try:
                actions = np.load(actions_path, allow_pickle=False)
                if actions.shape != (frame_count - 1, 4) or not np.isfinite(actions).all():
                    raise ValueError(f"expected finite actions with shape {(frame_count - 1, 4)}")
            except (OSError, TypeError, ValueError) as exc:
                skipped.append({"folder": path.relative_to(root).as_posix(), "reason": "invalid_actions", "error": str(exc)})
                continue
            source_path = metadata.get("source_path")
            if isinstance(source_path, str) and source_root.is_dir():
                sidecar_path = source_root / Path(source_path).with_suffix(".json")
                if sidecar_path.is_file():
                    try:
                        sidecar = _read_sidecar(sidecar_path)
                        sidecar_count = len(sidecar)
                        [_action(item) for item in sidecar]
                    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        skipped.append({"folder": path.relative_to(root).as_posix(), "reason": "invalid_action", "error": str(exc)})
                        continue
                    if sidecar_count != frame_count:
                        skipped.append(
                            {
                                "folder": path.relative_to(root).as_posix(),
                                "reason": "sidecar_frame_count_mismatch",
                                "metadata_count": sidecar_count,
                                "frame_count": frame_count,
                            }
                        )
                        continue
            elif isinstance(metadata.get("frames_metadata"), list):
                frames_metadata = metadata["frames_metadata"]
                if len(frames_metadata) != frame_count:
                    skipped.append(
                        {
                            "folder": path.relative_to(root).as_posix(),
                            "reason": "action_frame_count_mismatch",
                            "metadata_count": len(frames_metadata),
                            "frame_count": frame_count,
                        }
                    )
                    continue
                try:
                    [_action(item) for item in frames_metadata]
                except (TypeError, ValueError) as exc:
                    skipped.append({"folder": path.relative_to(root).as_posix(), "reason": "invalid_action", "error": str(exc)})
                    continue
            records.append(
                {
                    "folder": path.relative_to(root).as_posix(),
                    "split": split,
                    "frame_count": frame_count,
                }
            )
    manifest = write_manifest(root, records, dataset_info={
        "dataset": "loopnav", "manifest_kind": "run", "split_strategy": "run_random",
        "action_storage": "transition",
        "split_ratio": split_ratio, "seed": seed,
        "skipped": skipped,
    })
    _write_json(root / "action_schema.json", {
        "name": "loopnav_true_action",
        "version": 1,
        "frame_relation": "action[t] maps frame[t] -> frame[t+1]",
        "dim": 4,
        "dtype": "float32",
        "fields": [
            {"name": "forward", "source_path": "forward", "dim": 1},
            {"name": "jump", "source_path": "jump", "dim": 1},
            {"name": "camera_h", "source_path": "camera_h", "dim": 1},
            {"name": "camera_v", "source_path": "camera_v", "dim": 1},
        ],
    })
    return {
        "dataset": "loopnav",
        "status": "finalized",
        "manifest": str(manifest),
        "records": len(records),
        "skipped": skipped,
    }


class LoopNavWindowSampler:
    """Generate deterministic run-level windows from manifest folders."""

    def __init__(
        self,
        *,
        split: str = "train",
        seq_len: int = 16,
        stride: int | None = None,
        frame_skip: int = 1,
        window_mode: str = "contiguous",
    ) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if frame_skip != 1:
            raise ValueError("LoopNav sampling currently requires frame_skip=1")
        if window_mode != "contiguous":
            raise ValueError("LoopNav sampling requires window_mode='contiguous'")
        self.split = normalize_split(split)
        self.seq_len = int(seq_len)
        self.window_stride = int(stride or seq_len)
        if self.window_stride <= 0:
            raise ValueError("LoopNav window stride must be positive")

    def count_windows(self, frame_count: int) -> int:
        available = int(frame_count) - self.seq_len
        if available < 0:
            return 0
        return available // self.window_stride + 1

    def build_specs(
        self,
        folder_records: list[Mapping[str, Any]],
        *,
        root: Path,
        load_actions: bool = True,
    ) -> list[WindowSpec]:
        specs: list[WindowSpec] = []
        for folder_record in folder_records:
            context = folder_context(
                root, folder_record, load_actions=load_actions
            )
            for start in range(
                0,
                context.frame_count - self.seq_len + 1,
                self.window_stride,
            ):
                run_id = str(
                    context.metadata.get(
                        "video_id", context.metadata.get("run_id", context.folder.name)
                    )
                )
                indices = tuple(range(start, start + self.seq_len))
                specs.append(
                    WindowSpec(
                        folder=context.folder,
                        split=context.split,
                        sample_id=f"{run_id}-{start}",
                        video_id=run_id,
                        frame_count=context.frame_count,
                        action_count=context.action_count,
                        frame_indices=indices,
                        metadata={
                            **context.metadata,
                            "run_id": run_id,
                            "window_start": start,
                            "window_stride": self.window_stride,
                        },
                    )
                )
        if not specs:
            raise ValueError(f"No usable LoopNav windows for split={self.split!r}")
        return specs

    def select(self, spec: WindowSpec, *, sample_index: int) -> WindowSelection:
        del sample_index
        if spec.frame_indices is None:
            raise ValueError(f"LoopNav window has no frame indices: {spec.sample_id}")
        action_indices = spec.frame_indices[:-1]
        if spec.action_count is None or (
            action_indices and max(action_indices) >= spec.action_count
        ):
            action_indices = None
        return WindowSelection(
            frame_indices=spec.frame_indices,
            action_indices=action_indices,
            metadata=spec.metadata,
        )


def build_loopnav_window_sampler(
    *,
    split: str,
    seq_len: int,
    frame_skip: int,
    window_mode: str,
    window_stride: int | None,
    seed: int,
    params: Mapping[str, Any],
) -> WindowSampler:
    del seed, params
    return LoopNavWindowSampler(
        split=split,
        seq_len=seq_len,
        stride=window_stride,
        frame_skip=frame_skip,
        window_mode=window_mode,
    )


class _LoopNavPlugin:
    name = "loopnav"
    aliases: tuple[str, ...] = ()
    window_sampler_factory = staticmethod(build_loopnav_window_sampler)

    def download(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return download_loopnav(data_root, **kwargs)

    def extract(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return extract_loopnav(data_root, **kwargs)

    def finalize(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return finalize_loopnav(data_root, **kwargs)

    def validate(self, data_root: str | Path, **_: Any) -> Mapping[str, Any]:
        records = read_manifest(_root(data_root), check_files=True)
        return {"dataset": self.name, "status": "ready", "records": len(records)}


LOOPNAV_PLUGIN = _LoopNavPlugin()
PLUGIN = LOOPNAV_PLUGIN


__all__ = [
    "LOOPNAV_PLUGIN",
    "LoopNavWindowSampler",
    "build_loopnav_window_sampler",
    "download_loopnav",
    "extract_loopnav",
    "finalize_loopnav",
]
