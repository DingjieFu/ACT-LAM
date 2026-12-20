"""RECON/NWM trajectory preparation and DiLA-compatible dataset loading."""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
from PIL import Image

from ..prepared_dataset import (
    WindowSampler,
    WindowSelection,
    WindowSpec,
    folder_context,
    list_frame_files,
    normalize_split,
    read_manifest,
    write_manifest,
)


RECON_SOURCE_URL = "https://rail.eecs.berkeley.edu/datasets/recon-navigation/"
RECON_ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets" / "recon"


def _root(data_root: str | Path) -> Path:
    return Path(data_root).expanduser() / "recon"


def _frames_root(root: Path, value: str | Path | None) -> Path:
    frames_root = Path(value).expanduser() if value is not None else root / "frames"
    try:
        frames_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("RECON frames_root must be inside the dataset root") from exc
    return frames_root


def _source_root(root: Path) -> Path:
    source = root / "source"
    if source.is_dir():
        return source
    raise FileNotFoundError(
        f"RECON source is missing at {source}; pass --source-dir or place the archive there"
    )



def _download_archive(source_url: str, archive: Path, *, connections: int) -> None:
    configured = os.environ.get("ACT_LAM_ARIA2C")
    sibling = Path(os.sys.executable).with_name("aria2c")
    executable = configured or (str(sibling) if sibling.is_file() else "aria2c")
    resolved = shutil.which(executable)
    if resolved is None:
        raise RuntimeError(
            "aria2c is required for RECON downloads; install it in the active environment "
            "or set ACT_LAM_ARIA2C to its executable path"
        )
    executable = resolved
    connection_count = max(int(connections), 1)
    command = [
        executable,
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
        source_url,
    ]
    subprocess.run(command, check=True)


def _stage_source(
    root: Path,
    source_dir: str | Path | None,
    source_url: str | None,
    *,
    workers: int = 16,
) -> Path:
    source = root / "source"
    if source.is_dir() and any(source.iterdir()):
        return source
    root.mkdir(parents=True, exist_ok=True)
    if source_dir:
        candidate = Path(source_dir).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"RECON source directory does not exist: {candidate}")
        if candidate.is_dir():
            source.symlink_to(candidate, target_is_directory=True)
            return source
        archive = root / ".source" / candidate.name
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, archive)
        shutil.unpack_archive(str(archive), str(source))
        return source
    if source_url:
        archive = root / ".source" / "recon-download.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        _download_archive(source_url, archive, connections=workers)
        shutil.unpack_archive(str(archive), str(source))
        return source
    raise FileNotFoundError(
        f"RECON source is missing at {source}; source URL is {RECON_SOURCE_URL}"
    )


def _data_root(source: Path) -> Path:
    return source / "data" if (source / "data").is_dir() else source


def _split_file(
    root: Path,
    split: str,
    *,
    source: Path | None = None,
    split_dir: str | Path | None = None,
) -> Path:
    """Locate a NWM-compatible split, including ACT-LAM's packaged copy."""

    logical_split = normalize_split(split)
    normalized = "test" if logical_split == "validation" else "train"
    candidates: list[Path] = []
    if split_dir is not None:
        split_root = Path(split_dir).expanduser()
        candidates.extend(
            [
                split_root / normalized / "traj_names.txt",
                split_root / "recon" / normalized / "traj_names.txt",
            ]
        )
    # Finalized ACT-LAM data keeps the public split name (validation), while the
    # original NWM release calls that split ``test``. Prefer the local copy so
    # finalization still works after the source archive has been removed.
    if logical_split == "validation":
        candidates.append(root / "splits" / "validation" / "traj_names.txt")
    candidates.append(root / "splits" / normalized / "traj_names.txt")
    if source is not None:
        candidates.extend(
            [
                source / "data_splits" / normalized / "traj_names.txt",
                source / "splits" / normalized / "traj_names.txt",
            ]
        )
    candidates.append(RECON_ASSET_ROOT / normalized / "traj_names.txt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    formatted = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"RECON trajectory split file does not exist for {normalized!r}; checked: {formatted}"
    )


def _split_names(
    root: Path,
    split: str,
    *,
    source: Path | None = None,
    split_dir: str | Path | None = None,
) -> list[str]:
    path = _split_file(root, split, source=source, split_dir=split_dir)
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_traj(path: Path) -> Mapping[str, Any]:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, Mapping):
        raise ValueError(f"RECON trajectory must be a mapping: {path}")
    return value


def _numeric_images(folder: Path) -> list[Path]:
    return list_frame_files(folder)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_traj_data(path: Path, position: np.ndarray, yaw: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        pickle.dump(
            {"position": position, "yaw": yaw},
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(temporary, path)


def _save_recon_metadata(
    destination: Path,
    *,
    trajectory_id: str,
    frame_count: int,
    source_path: str,
    source_format: str,
    position: np.ndarray,
    yaw: np.ndarray,
    include_pose: bool = False,
) -> None:
    if include_pose:
        np.save(destination / "position.npy", position)
        np.save(destination / "yaw.npy", yaw)
        _write_traj_data(destination / "traj_data.pkl", position, yaw)
    metadata = {
        "dataset": "recon",
        "trajectory_id": trajectory_id,
        "video_id": trajectory_id,
        "frame_count": int(frame_count),
        "source_format": source_format,
        "source_path": source_path,
        "image_field": (
            "images/rgb_left" if source_format == "hdf5" else "processed_jpeg"
        ),
    }
    if include_pose:
        metadata["pose_fields"] = ["position", "yaw"]
    _write_json(destination / "metadata.json", metadata)


def _decode_hdf5_frame(value: Any) -> Image.Image:
    if isinstance(value, np.ndarray):
        value = value.tobytes()
    elif isinstance(value, np.bytes_):
        value = bytes(value)
    elif not isinstance(value, (bytes, bytearray)):
        value = bytes(value)
    return Image.open(io.BytesIO(value)).convert("RGB")


def _extract_hdf5_trajectory(
    source_path: Path,
    destination: Path,
    trajectory_id: str,
    include_pose: bool = False,
) -> None:
    with h5py.File(source_path, "r") as handle:
        image_dataset = handle["images/rgb_left"]
        frame_count = int(image_dataset.shape[0])
        if frame_count < 2:
            raise ValueError("RECON trajectory has fewer than two RGB frames")
        if include_pose:
            raw_position = np.asarray(handle["jackal/position"], dtype=np.float32)
            position = raw_position[:, :2]
            yaw = np.asarray(handle["jackal/yaw"], dtype=np.float32).reshape(-1)
            if position.shape[0] != frame_count or yaw.shape[0] != frame_count:
                raise ValueError(
                    "RECON image/pose lengths differ: "
                    f"images={frame_count}, position={position.shape[0]}, yaw={yaw.shape[0]}"
                )
        else:
            position = np.empty((0, 2), dtype=np.float32)
            yaw = np.empty((0,), dtype=np.float32)
        for index in range(frame_count):
            image = _decode_hdf5_frame(image_dataset[index])
            try:
                image.save(destination / f"frame_{index:06d}.jpg", quality=95)
            finally:
                image.close()
    _save_recon_metadata(
        destination,
        trajectory_id=trajectory_id,
        frame_count=frame_count,
        source_path=source_path.name,
        source_format="hdf5",
        position=position,
        yaw=yaw,
        include_pose=include_pose,
    )


def _extract_processed_trajectory(
    source_folder: Path,
    destination: Path,
    trajectory_id: str,
    include_pose: bool = False,
) -> None:
    trajectory_file = source_folder / "traj_data.pkl"
    if not source_folder.is_dir() or not trajectory_file.is_file():
        raise FileNotFoundError(f"RECON processed trajectory is missing: {source_folder}")
    images = _numeric_images(source_folder)
    if len(images) < 2:
        raise ValueError("RECON trajectory has fewer than two RGB frames")
    if include_pose:
        trajectory = _load_traj(trajectory_file)
        position = np.asarray(trajectory.get("position"), dtype=np.float32)
        yaw = np.asarray(trajectory.get("yaw", np.zeros(len(position))), dtype=np.float32).reshape(-1)
        if position.shape[0] != len(images) or yaw.shape[0] != len(images):
            raise ValueError("RECON processed image and pose lengths differ")
    else:
        position = np.empty((0, 3), dtype=np.float32)
        yaw = np.empty((0,), dtype=np.float32)
    for index, image in enumerate(images):
        with Image.open(image) as handle:
            handle.convert("RGB").save(destination / f"frame_{index:06d}.jpg", quality=95)
    _save_recon_metadata(
        destination,
        trajectory_id=trajectory_id,
        frame_count=len(images),
        source_path=str(source_folder),
        source_format="processed",
        position=position,
        yaw=yaw,
        include_pose=include_pose,
    )


def download_recon(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    _stage_source(root, kwargs.get("source_dir"), kwargs.get("source_url"), workers=int(kwargs.get("workers", 16)))
    return {"dataset": "recon", "root": str(root), "status": "source_ready"}


def extract_recon(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    source = _stage_source(root, kwargs.get("source_dir"), kwargs.get("source_url"), workers=int(kwargs.get("workers", 16)))
    data = _data_root(source)
    frame_root = _frames_root(root, kwargs.get("frames_root"))
    frame_root.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for split in ("train", "validation"):
        names.extend(
            _split_names(
                root,
                split,
                source=source,
                split_dir=kwargs.get("split_dir"),
            )
        )
    if not names:
        raise FileNotFoundError("RECON has no train/test trajectory lists")
    hdf5_files = {path.stem: path for path in source.rglob("*.hdf5") if path.is_file()}
    seen: set[str] = set()
    extracted = 0
    skipped: list[dict[str, str]] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        destination = frame_root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        marker = destination / ".complete"
        metadata_path = destination / "metadata.json"
        if marker.is_file() and metadata_path.is_file() and not kwargs.get("overwrite", False):
            extracted += 1
            continue
        temporary = frame_root / f".{name}.tmp-{__import__('os').getpid()}"
        temporary.parent.mkdir(parents=True, exist_ok=True)
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        try:
            include_pose = bool(kwargs.get("include_pose", False))
            if name in hdf5_files:
                _extract_hdf5_trajectory(hdf5_files[name], temporary, name, include_pose=include_pose)
            else:
                _extract_processed_trajectory(data / name, temporary, name, include_pose=include_pose)
            (temporary / ".complete").write_text("complete\n", encoding="ascii")
            if destination.exists():
                shutil.rmtree(destination)
            temporary.replace(destination)
            extracted += 1
        except Exception as exc:
            shutil.rmtree(temporary, ignore_errors=True)
            skipped.append({"trajectory_id": name, "error": str(exc)})
            print(f"WARNING: skipping RECON trajectory {name}: {exc}")
    return {
        "dataset": "recon",
        "status": "extracted",
        "trajectories": extracted,
        "skipped": skipped,
        "split_trajectories": len(seen),
        "unlisted_source_files": sorted(set(hdf5_files) - seen),
    }


def finalize_recon(data_root: str | Path, **kwargs: Any) -> dict[str, Any]:
    root = _root(data_root)
    frames_root = _frames_root(root, kwargs.get("frames_root"))
    source = root / "source"
    split_dir = kwargs.get("split_dir")
    records: list[dict[str, Any]] = []
    split_output = root / "splits"
    (split_output / "train").mkdir(parents=True, exist_ok=True)
    (split_output / "validation").mkdir(parents=True, exist_ok=True)
    for split_name, manifest_split in (("train", "train"), ("validation", "validation")):
        source_for_split = source if source.is_dir() else None
        split_file = _split_file(
            root,
            manifest_split,
            source=source_for_split,
            split_dir=split_dir,
        )
        for name in _split_names(
            root,
            manifest_split,
            source=source_for_split,
            split_dir=split_dir,
        ):
            folder = frames_root / name
            if not folder.is_dir() or not (folder / ".complete").is_file():
                continue
            target_list = split_output / split_name / "traj_names.txt"
            if split_file.is_file() and not target_list.exists():
                shutil.copy2(split_file, target_list)
            metadata_path = folder / "metadata.json"
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                frame_count = int(metadata["frame_count"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"RECON metadata is missing a valid frame_count: {metadata_path}"
                ) from exc
            records.append(
                {
                    "folder": folder.relative_to(root).as_posix(),
                    "split": split_name,
                    "frame_count": frame_count,
                }
            )
    if not records:
        raise ValueError("No complete RECON trajectories are available")
    manifest = write_manifest(root, records, dataset_info={
        "dataset": "recon", "manifest_kind": "trajectory", "split_strategy": "official_lists",
        "action_storage": "none",
    })
    (root / "action_schema.json").unlink(missing_ok=True)
    return {"dataset": "recon", "status": "finalized", "manifest": str(manifest), "records": len(records)}


class ReconWindowSampler:
    """RECON context-plus-random-goal sampling over manifest folders."""

    def __init__(
        self,
        *,
        split: str = "train",
        seq_len: int = 16,
        min_dist_cat: int = 3,
        max_dist_cat: int = 10,
        traj_stride: int = 1,
        seed: int = 42,
        frame_skip: int = 1,
        window_mode: str = "recon",
    ) -> None:
        if seq_len <= 1 or min_dist_cat <= 0 or max_dist_cat < min_dist_cat:
            raise ValueError("Invalid RECON sequence or goal-distance configuration")
        if frame_skip != 1:
            raise ValueError("RECON sampling currently requires frame_skip=1")
        if window_mode != "recon":
            raise ValueError("RECON sampling requires window_mode='recon'")
        self.split = normalize_split(split)
        self.seq_len = int(seq_len)
        self.context_size = seq_len - 1
        self.min_dist_cat = int(min_dist_cat)
        self.max_dist_cat = int(max_dist_cat)
        self.traj_stride = int(traj_stride)
        self.seed = int(seed)

    def count_windows(self, frame_count: int) -> int:
        begin, end = self._index_bounds(int(frame_count))
        if end <= begin:
            return 0
        return (end - begin + self.traj_stride - 1) // self.traj_stride

    def _index_bounds(self, frame_count: int) -> tuple[int, int]:
        if self.split == "train":
            # A train sample needs context plus one valid random goal.
            return self.context_size - 1, frame_count - self.min_dist_cat
        # Validation is a standalone contiguous sequence, matching the
        # sequence returned by DiLA's NWM validation factory.
        return 0, frame_count - self.seq_len + 1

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
            begin, end = self._index_bounds(context.frame_count)
            for current in range(
                begin,
                end,
                self.traj_stride,
            ):
                trajectory_id = str(context.metadata["video_id"])
                metadata = {
                    **context.metadata,
                    "trajectory_id": trajectory_id,
                }
                if self.split == "train":
                    min_goal = max(self.min_dist_cat, 1)
                    max_goal = min(self.max_dist_cat, context.frame_count - current - 1)
                    if min_goal > max_goal:
                        continue
                    metadata.update(
                        {
                            "current_index": current,
                            "min_goal": min_goal,
                            "max_goal": max_goal,
                        }
                    )
                else:
                    metadata["window_start"] = current
                specs.append(
                    WindowSpec(
                        folder=context.folder,
                        split=context.split,
                        sample_id=f"{trajectory_id}-{current}",
                        video_id=trajectory_id,
                        frame_count=context.frame_count,
                        action_count=context.action_count,
                        frame_indices=None,
                        metadata=metadata,
                    )
                )
        if not specs:
            raise ValueError(f"No usable RECON samples for split={self.split!r}")
        return specs

    def select(self, spec: WindowSpec, *, sample_index: int) -> WindowSelection:
        if self.split == "train":
            current = int(spec.metadata["current_index"])
            min_goal = int(spec.metadata["min_goal"])
            max_goal = int(spec.metadata["max_goal"])
            rng = np.random.default_rng(self.seed + sample_index)
            goal_offset = int(rng.integers(min_goal, max_goal + 1))
            frame_indices = tuple(
                list(range(current - self.context_size + 1, current + 1))
                + [current + goal_offset]
            )
            sample_mode = "context_goal"
            action_indices = None
        else:
            window_start = int(spec.metadata["window_start"])
            frame_indices = tuple(range(window_start, window_start + self.seq_len))
            goal_offset = None
            sample_mode = "future_sequence"
            candidate_actions = frame_indices[:-1]
            if (
                spec.action_count is not None
                and candidate_actions
                and max(candidate_actions) < spec.action_count
            ):
                action_indices = candidate_actions
            else:
                action_indices = None
        metadata = {
            **spec.metadata,
            "sample_mode": sample_mode,
            "context_indices": list(frame_indices[: self.context_size]),
            "goal_index": frame_indices[-1],
            "goal_offset": goal_offset,
        }
        return WindowSelection(
            frame_indices=frame_indices,
            action_indices=action_indices,
            metadata=metadata,
        )


def build_recon_window_sampler(
    *,
    split: str,
    seq_len: int,
    frame_skip: int,
    window_mode: str,
    window_stride: int | None,
    seed: int,
    params: Mapping[str, Any],
) -> WindowSampler:
    del window_stride
    return ReconWindowSampler(
        split=split,
        seq_len=seq_len,
        min_dist_cat=int(params.get("min_dist_cat", 3)),
        max_dist_cat=int(params.get("max_dist_cat", 10)),
        traj_stride=int(params.get("traj_stride", 1)),
        seed=seed,
        frame_skip=frame_skip,
        window_mode=window_mode,
    )


class _ReconPlugin:
    name = "recon"
    aliases = ("nwm",)
    window_sampler_factory = staticmethod(build_recon_window_sampler)

    def download(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return download_recon(data_root, **kwargs)

    def extract(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return extract_recon(data_root, **kwargs)

    def finalize(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return finalize_recon(data_root, **kwargs)

    def validate(self, data_root: str | Path, **_: Any) -> Mapping[str, Any]:
        records = read_manifest(_root(data_root), check_files=True)
        return {"dataset": self.name, "status": "ready", "records": len(records)}


RECON_PLUGIN = _ReconPlugin()
PLUGIN = RECON_PLUGIN


__all__ = [
    "RECON_PLUGIN",
    "ReconWindowSampler",
    "build_recon_window_sampler",
    "download_recon",
    "extract_recon",
    "finalize_recon",
]
