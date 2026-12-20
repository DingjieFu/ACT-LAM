"""Generic folder-manifest reader for prepared ACT-LAM datasets."""

from __future__ import annotations

import json
import os
import re
from bisect import bisect_right
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence, TypeVar

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


MANIFEST_FILENAME = "manifest.jsonl"
MANIFEST_INDEX_FILENAME = "manifest.index.json"
DATASET_INFO_FILENAME = "dataset_info.json"
READY_MARKER = ".complete"
FRAME_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_FRAME_NUMBER_PATTERN = re.compile(r"\d+")
T = TypeVar("T")


@dataclass(frozen=True)
class PretrainingSample(MappingABC[str, Any]):
    """Visual-only sample returned when action labels are disabled."""

    observations: torch.Tensor
    sequence_id: str
    frame_indices: torch.Tensor
    dataset_name: str
    metadata: Mapping[str, Any]
    sample_id: str = ""

    def _values(self) -> dict[str, Any]:
        return {
            "input_kind": "rgb",
            "observations": self.observations,
            "sequence_id": self.sequence_id,
            "video_id": self.sequence_id,
            "sample_id": self.sample_id,
            "frame_indices": self.frame_indices,
            "metadata": dict(self.metadata),
        }

    def __getitem__(self, key: str) -> Any:
        return self._values()[key]

    def __iter__(self):
        return iter(self._values())

    def __len__(self) -> int:
        return len(self._values())


@dataclass(frozen=True)
class RawActionWindow(MappingABC[str, Any]):
    """Raw RGB window plus aligned true transition actions.

    This is the prepared-data contract. It intentionally contains no
    representation states or LAM latent actions; those belong to the
    downstream feature contract.
    """

    observations: torch.Tensor
    actions: torch.Tensor | None
    sequence_id: str
    frame_indices: torch.Tensor
    dataset_name: str
    action_mask: torch.Tensor | None = None
    action_schema: str | None = None
    metadata: Mapping[str, Any] | None = None
    sample_id: str = ""

    def _values(self) -> dict[str, Any]:
        return {
            "input_kind": "rgb",
            "observations": self.observations,
            "actions": self.actions,
            "action_mask": self.action_mask,
            "action_schema": self.action_schema,
            "sequence_id": self.sequence_id,
            "video_id": self.sequence_id,
            "sample_id": self.sample_id,
            "frame_indices": self.frame_indices,
            "metadata": dict(self.metadata or {}),
        }

    def __getitem__(self, key: str) -> Any:
        return self._values()[key]

    def __iter__(self):
        return iter(self._values())

    def __len__(self) -> int:
        return len(self._values())



@dataclass(frozen=True)
class FolderRecord:
    folder: str
    split: str
    frame_count: int


@dataclass(frozen=True)
class WindowSpec:
    """A manifest-derived sample description before RGB decoding."""

    folder: Path
    split: str
    sample_id: str
    video_id: str
    frame_count: int
    action_count: int | None
    frame_indices: tuple[int, ...] | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class WindowSelection:
    """Concrete frame/action positions selected for one runtime sample."""

    frame_indices: tuple[int, ...]
    action_indices: tuple[int, ...] | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ManifestIndex:
    """Compact random-access index for a finalized folder manifest."""

    root: Path
    offsets: tuple[int, ...]
    lengths: tuple[int, ...]
    splits: tuple[str, ...]
    frame_counts: tuple[int, ...]

    @property
    def record_count(self) -> int:
        return len(self.offsets)

    @classmethod
    def load(cls, root: str | Path) -> "ManifestIndex":
        dataset_root = Path(root).expanduser()
        path = dataset_root / MANIFEST_INDEX_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"Prepared dataset index does not exist: {path}; run finalize first"
            )
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid prepared dataset index: {path}") from exc
        if not isinstance(value, Mapping) or value.get("version") != 1:
            raise ValueError(f"Unsupported prepared dataset index: {path}")
        try:
            offsets = tuple(int(item) for item in value["offsets"])
            lengths = tuple(int(item) for item in value["lengths"])
            splits = tuple(normalize_split(item) for item in value["splits"])
            frame_counts = tuple(int(item) for item in value["frame_counts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Prepared dataset index arrays are invalid: {path}") from exc
        size = len(offsets)
        if not size or any(len(items) != size for items in (lengths, splits, frame_counts)):
            raise ValueError(f"Prepared dataset index arrays have inconsistent lengths: {path}")
        if any(offset < 0 or length <= 0 or count <= 0 for offset, length, count in zip(offsets, lengths, frame_counts, strict=True)):
            raise ValueError(f"Prepared dataset index contains invalid values: {path}")
        return cls(dataset_root, offsets, lengths, splits, frame_counts)

    @lru_cache(maxsize=1024)
    def read_record(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self.record_count:
            raise IndexError(f"Manifest record index {index} is outside [0, {self.record_count})")
        manifest_path = self.root / MANIFEST_FILENAME
        with manifest_path.open("rb") as handle:
            handle.seek(self.offsets[index])
            raw = handle.read(self.lengths[index])
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid manifest record at index {index}: {manifest_path}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"Manifest record {index} is not an object")
        record = _normalize_record(value, index)
        if record["split"] != self.splits[index] or record["frame_count"] != self.frame_counts[index]:
            raise ValueError(f"Manifest index is stale for record {index}: {manifest_path}")
        return record


class WindowSampler(Protocol):
    """Dataset-specific window policy used by the shared RGB loader."""

    def count_windows(self, frame_count: int) -> int: ...

    def build_specs(
        self,
        folder_records: Sequence[Mapping[str, Any]],
        *,
        root: Path,
        load_actions: bool = True,
    ) -> Sequence[WindowSpec]: ...

    def select(self, spec: WindowSpec, *, sample_index: int) -> WindowSelection: ...


@dataclass(frozen=True)
class FolderContext:
    folder: Path
    split: str
    frame_count: int
    action_count: int | None
    metadata: Mapping[str, Any]


def _require_non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Manifest field {field!r} must be a non-empty string")
    return value


def normalize_split(value: Any) -> str:
    split = _require_non_empty_string(value, "split").strip()
    return {"val": "validation", "valid": "validation"}.get(split, split)


def _frame_sort_key(path: Path) -> tuple[int, int, tuple[int, ...], str]:
    numbers = _FRAME_NUMBER_PATTERN.findall(path.stem)
    if not numbers:
        return (1, 0, (), path.name)
    return (0, int(numbers[-1]), tuple(int(value) for value in numbers[:-1]), path.name)


def list_frame_files(folder: str | Path) -> list[Path]:
    directory = Path(folder)
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in FRAME_EXTENSIONS
        ),
        key=_frame_sort_key,
    )


def _folder_path(root: Path, value: Any, field: str = "folder") -> Path:
    raw = _require_non_empty_string(value, field)
    path = Path(raw).expanduser()
    resolved = path if path.is_absolute() else root / path
    if not resolved.is_dir():
        raise FileNotFoundError(f"Manifest {field} does not exist: {resolved}")
    return resolved


def _positive_frame_count(value: Any, index: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Manifest record {index} frame_count must be a positive integer")
    try:
        frame_count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Manifest record {index} frame_count must be a positive integer"
        ) from exc
    if frame_count <= 0:
        raise ValueError(f"Manifest record {index} frame_count must be positive")
    return frame_count


def _normalize_record(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"Manifest record {index} must be an object")
    folder = _require_non_empty_string(record.get("folder"), "folder")
    if "frame_count" not in record:
        raise ValueError(f"Manifest record {index} is missing required field 'frame_count'")
    return {
        "folder": folder,
        "split": normalize_split(record.get("split")),
        "frame_count": _positive_frame_count(record["frame_count"], index),
    }


def validate_manifest(
    root: str | Path,
    records: Iterable[Mapping[str, Any]],
    *,
    check_files: bool = True,
) -> list[dict[str, Any]]:
    """Validate folder-level records before they become loadable."""

    dataset_root = Path(root).expanduser()
    normalized_records: list[dict[str, Any]] = []
    seen_folders: set[str] = set()
    for index, raw_record in enumerate(records):
        record = _normalize_record(raw_record, index)
        if record["folder"] in seen_folders:
            raise ValueError(f"Manifest contains duplicate folder: {record['folder']}")
        seen_folders.add(record["folder"])
        if check_files:
            _folder_path(dataset_root, record["folder"])
        normalized_records.append(record)
    if not normalized_records:
        raise ValueError(f"Manifest has no records: {dataset_root}")
    return normalized_records


def write_manifest(
    root: str | Path,
    records: Iterable[Mapping[str, Any]],
    *,
    dataset_info: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> Path:
    """Atomically write a folder-level JSONL manifest and ready marker."""

    dataset_root = Path(root).expanduser()
    dataset_root.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_root / MANIFEST_FILENAME
    marker_path = dataset_root / READY_MARKER
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    normalized_records = validate_manifest(dataset_root, records)
    marker_path.unlink(missing_ok=True)
    temporary_manifest = manifest_path.with_name(
        f".{manifest_path.name}.tmp-{os.getpid()}"
    )
    index_path = dataset_root / MANIFEST_INDEX_FILENAME
    temporary_index = index_path.with_name(
        f".{index_path.name}.tmp-{os.getpid()}"
    )
    offsets: list[int] = []
    lengths: list[int] = []
    splits: list[str] = []
    frame_counts: list[int] = []
    try:
        with temporary_manifest.open("wb") as handle:
            for record in normalized_records:
                encoded = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
                offsets.append(handle.tell())
                lengths.append(len(encoded))
                splits.append(record["split"])
                frame_counts.append(record["frame_count"])
                handle.write(encoded)
        temporary_index.write_text(
            json.dumps(
                {
                    "version": 1,
                    "manifest": MANIFEST_FILENAME,
                    "offsets": offsets,
                    "lengths": lengths,
                    "splits": splits,
                    "frame_counts": frame_counts,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        os.replace(temporary_manifest, manifest_path)
        os.replace(temporary_index, index_path)
        if dataset_info is not None:
            temporary_info = dataset_root / f".{DATASET_INFO_FILENAME}.tmp-{os.getpid()}"
            temporary_info.write_text(
                json.dumps(dict(dataset_info), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_info, dataset_root / DATASET_INFO_FILENAME)
        marker_path.write_text("ready\n", encoding="ascii")
    finally:
        temporary_manifest.unlink(missing_ok=True)
        temporary_index.unlink(missing_ok=True)
    return manifest_path


def build_manifest_index(root: str | Path) -> Path:
    """Build the compact index once for an existing finalized manifest."""

    dataset_root = Path(root).expanduser()
    manifest_path = dataset_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepared dataset manifest does not exist: {manifest_path}")
    offsets: list[int] = []
    lengths: list[int] = []
    splits: list[str] = []
    frame_counts: list[int] = []
    seen_folders: set[str] = set()
    with manifest_path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON in manifest: {manifest_path}") from exc
            record = _normalize_record(value, len(offsets))
            if record["folder"] in seen_folders:
                raise ValueError(f"Manifest contains duplicate folder: {record['folder']}")
            seen_folders.add(record["folder"])
            offsets.append(offset)
            lengths.append(len(line))
            splits.append(record["split"])
            frame_counts.append(record["frame_count"])
    if not offsets:
        raise ValueError(f"Manifest has no records: {manifest_path}")
    index_path = dataset_root / MANIFEST_INDEX_FILENAME
    temporary_index = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
    temporary_index.write_text(
        json.dumps(
            {
                "version": 1,
                "manifest": MANIFEST_FILENAME,
                "offsets": offsets,
                "lengths": lengths,
                "splits": splits,
                "frame_counts": frame_counts,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    os.replace(temporary_index, index_path)
    return index_path


def validate_manifest_index(root: str | Path) -> dict[str, Any]:
    index = ManifestIndex.load(root)
    if not (index.root / MANIFEST_FILENAME).is_file():
        raise FileNotFoundError(f"Manifest does not exist: {index.root / MANIFEST_FILENAME}")
    if not (index.root / READY_MARKER).is_file():
        raise RuntimeError(f"Prepared dataset is not finalized: {index.root}")
    return {"records": index.record_count, "root": str(index.root)}


def read_manifest(
    root: str | Path,
    *,
    split: str | None = None,
    check_files: bool = True,
) -> list[dict[str, Any]]:
    dataset_root = Path(root).expanduser()
    manifest_path = dataset_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepared dataset manifest does not exist: {manifest_path}")
    if not (dataset_root / READY_MARKER).is_file():
        raise RuntimeError(f"Prepared dataset is not finalized: {dataset_root}")
    raw_records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in manifest {manifest_path}:{line_number}"
                ) from exc
            if not isinstance(value, Mapping):
                raise ValueError(f"Manifest record {line_number} is not an object")
            raw_records.append(dict(value))
    records = validate_manifest(dataset_root, raw_records, check_files=check_files)
    if split is not None:
        normalized_split = normalize_split(split)
        records = [record for record in records if record["split"] == normalized_split]
    if not records:
        label = f" for split={split!r}" if split is not None else ""
        raise ValueError(f"Prepared dataset has no manifest records{label}: {dataset_root}")
    return records


def assign_random_splits(
    items: Sequence[T],
    ratios: Mapping[str, float],
    *,
    seed: int = 42,
) -> dict[str, list[T]]:
    """Assign units to named splits deterministically without duplicating split code."""

    if not items:
        return {normalize_split(name): [] for name in ratios}
    if not ratios or any(float(value) <= 0 for value in ratios.values()):
        raise ValueError("split ratios must be a non-empty mapping of positive values")
    items_with_names = [(normalize_split(name), float(value)) for name, value in ratios.items()]
    names = [name for name, _ in items_with_names]
    if len(set(names)) != len(names):
        raise ValueError("split ratio names must be unique after normalization")
    if len(items) < len(names):
        raise ValueError("not enough items to populate every requested split")

    weights = np.asarray([weight for _, weight in items_with_names], dtype=np.float64)
    exact = len(items) * weights / weights.sum()
    counts = np.floor(exact).astype(np.int64)
    for index in np.argsort(-(exact - counts))[: len(items) - int(counts.sum())]:
        counts[int(index)] += 1
    for index in range(len(counts)):
        if counts[index] == 0:
            donor = int(np.argmax(counts))
            if counts[donor] <= 1:
                raise ValueError("split ratios cannot populate every requested split")
            counts[donor] -= 1
            counts[index] = 1

    order = np.random.default_rng(seed).permutation(len(items))
    result: dict[str, list[T]] = {}
    cursor = 0
    for name, count in zip(names, counts.tolist(), strict=True):
        result[name] = [items[int(index)] for index in order[cursor : cursor + count]]
        cursor += count
    return result


def _read_folder_metadata(folder: Path) -> dict[str, Any]:
    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        return {}
    try:
        value = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid folder metadata: {metadata_path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"Folder metadata must be an object: {metadata_path}")
    return dict(value)


def _action_count(action_path: Path) -> int | None:
    if not action_path.is_file():
        return None
    actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
    if actions.ndim not in {1, 2}:
        raise ValueError(f"Actions must be rank-1 or rank-2: {action_path}")
    return int(actions.shape[0])


def folder_context(
    root: Path,
    record: Mapping[str, Any],
    *,
    load_actions: bool = True,
) -> FolderContext:
    """Resolve one manifest folder and collect metadata shared by all samplers."""

    folder = _folder_path(root, record["folder"])
    metadata = _read_folder_metadata(folder)
    video_id = str(
        metadata.get(
            "sequence_id",
            metadata.get(
                "video_id",
                metadata.get(
                    "episode_id",
                    metadata.get("trajectory_id", metadata.get("run_id", folder.name)),
                ),
            ),
        )
    )
    split = normalize_split(record["split"])
    return FolderContext(
        folder=folder,
        split=split,
        frame_count=int(record["frame_count"]),
        action_count=_action_count(folder / "actions.npy") if load_actions else None,
        metadata={
            "dataset": metadata.get("dataset"),
            "folder": str(record["folder"]),
            "video_id": video_id,
            "split": split,
            **metadata,
        },
    )


class GenericWindowSampler:
    """Generate fixed contiguous or uniformly sampled windows."""

    def __init__(
        self,
        *,
        seq_len: int,
        frame_skip: int,
        window_mode: str,
        window_stride: int | None,
    ) -> None:
        if window_mode not in {"contiguous", "uniform"}:
            raise ValueError("window_mode must be 'contiguous' or 'uniform'")
        self.seq_len = int(seq_len)
        self.frame_skip = int(frame_skip)
        self.window_mode = window_mode
        self.window_stride = window_stride

    def _window_indices(self, frame_count: int) -> list[tuple[int, ...]]:
        if self.window_mode == "uniform":
            if frame_count < self.seq_len:
                return []
            indices = np.linspace(
                0, frame_count, self.seq_len, endpoint=False, dtype=np.int64
            )
            return [tuple(int(index) for index in indices)]

        effective_span = self.seq_len * self.frame_skip
        if frame_count < effective_span:
            return []
        stride = self.window_stride or effective_span
        return [
            tuple(start + offset * self.frame_skip for offset in range(self.seq_len))
            for start in range(0, frame_count - effective_span + 1, stride)
        ]

    def count_windows(self, frame_count: int) -> int:
        return len(self._window_indices(int(frame_count)))

    def build_specs(
        self,
        folder_records: Sequence[Mapping[str, Any]],
        *,
        root: Path,
        load_actions: bool = True,
    ) -> Sequence[WindowSpec]:
        specs: list[WindowSpec] = []
        for folder_record in folder_records:
            context = folder_context(
                root, folder_record, load_actions=load_actions
            )
            window_index = 0
            for indices in self._window_indices(context.frame_count):
                action_indices = indices[:-1]
                if context.action_count is not None and action_indices:
                    if max(action_indices) >= context.action_count:
                        continue
                specs.append(
                    WindowSpec(
                        folder=context.folder,
                        split=context.split,
                        sample_id=f"{context.metadata['video_id']}-window-{window_index}",
                        video_id=str(context.metadata["video_id"]),
                        frame_count=context.frame_count,
                        action_count=context.action_count,
                        frame_indices=indices,
                        metadata={**context.metadata, "window_index": window_index},
                    )
                )
                window_index += 1
        return specs

    def select(self, spec: WindowSpec, *, sample_index: int) -> WindowSelection:
        del sample_index
        if spec.frame_indices is None:
            raise ValueError(f"Generic window spec has no frame indices: {spec.sample_id}")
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


class _LazySampleRecords(Sequence[dict[str, Any]]):
    def __init__(self, dataset: "PreparedFrameDataset") -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.dataset._window_for(index)
        record: dict[str, Any] = {
            "sample_id": window.sample_id,
            "folder": self.dataset._relative_folder(window.folder),
            "split": window.split,
            "metadata": dict(window.metadata),
        }
        if window.frame_indices is not None:
            record["frame_indices"] = list(window.frame_indices)
        return record


class _LazyVideoIds(Sequence[str]):
    def __init__(self, dataset: "PreparedFrameDataset") -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> str:
        return self.dataset._window_for(index).video_id


class PreparedFrameDataset(Dataset[Mapping[str, Any]]):
    """Load RGB/action samples from manifest folders using a registered window policy."""

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        seq_len: int = 16,
        image_size: int = 256,
        frame_skip: int = 1,
        window_mode: str = "contiguous",
        window_stride: int | None = None,
        transform: Any | None = None,
        check_files: bool = True,
        load_actions: bool = False,
        window_sampler: WindowSampler | None = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if frame_skip <= 0:
            raise ValueError("frame_skip must be positive")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if window_sampler is None and window_mode not in {"contiguous", "uniform"}:
            raise ValueError("window_mode must be 'contiguous' or 'uniform'")
        if window_stride is not None and window_stride <= 0:
            raise ValueError("window_stride must be positive when provided")

        self.root = Path(root).expanduser()
        self.split = normalize_split(split)
        self.seq_len = int(seq_len)
        self.image_size = int(image_size)
        self.frame_skip = int(frame_skip)
        self.window_mode = window_mode
        self.window_stride = window_stride
        self.load_actions = bool(load_actions)
        if self.load_actions and self.frame_skip != 1:
            raise ValueError(
                "True-action windows require frame_skip=1; "
                "frame_skip>1 needs dataset-specific action composition"
            )
        self.action_schema_name: str | None = None
        self.window_sampler = window_sampler or GenericWindowSampler(
            seq_len=self.seq_len,
            frame_skip=self.frame_skip,
            window_mode=self.window_mode,
            window_stride=self.window_stride,
        )
        self.transform = transform or transforms.Compose(
            [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        )
        del check_files
        self.manifest_index = ManifestIndex.load(self.root)
        if self.load_actions:
            schema_paths: list[Path] = [self.root / "action_schema.json"]
            if self.manifest_index.record_count:
                folder = _folder_path(
                    self.root, self.manifest_index.read_record(0)["folder"]
                )
                while folder != self.root.parent:
                    schema_paths.append(folder / "action_schema.json")
                    if folder == self.root:
                        break
                    folder = folder.parent
            for action_schema_path in schema_paths:
                if not action_schema_path.is_file():
                    continue
                value = json.loads(action_schema_path.read_text(encoding="utf-8"))
                if isinstance(value, Mapping):
                    identifier = (
                        value.get("name")
                        or value.get("schema_hash")
                        or value.get("dataset")
                    )
                    if identifier is not None:
                        self.action_schema_name = str(identifier)
                break
        self._record_indices: list[int] = []
        self._window_starts: list[int] = []
        self._window_counts: list[int] = []
        cursor = 0
        for record_index, split_name in enumerate(self.manifest_index.splits):
            if split_name != self.split:
                continue
            count = self.window_sampler.count_windows(
                self.manifest_index.frame_counts[record_index]
            )
            if count <= 0:
                continue
            self._record_indices.append(record_index)
            self._window_starts.append(cursor)
            self._window_counts.append(int(count))
            cursor += int(count)
        self._length = cursor
        if self._length <= 0:
            raise ValueError(
                f"No usable {self.split!r} windows for seq_len={self.seq_len} "
                f"in {self.root}"
            )
        self.records = _LazySampleRecords(self)
        self.video_ids = _LazyVideoIds(self)

    def _relative_folder(self, folder: Path) -> str:
        try:
            return folder.relative_to(self.root).as_posix()
        except ValueError:
            return folder.as_posix()

    def __len__(self) -> int:
        return self._length

    @lru_cache(maxsize=256)
    def _windows_for_record(self, record_index: int) -> tuple[WindowSpec, ...]:
        """Cache lightweight window descriptions, never RGB/action tensors."""

        record = self.manifest_index.read_record(record_index)
        return tuple(
            self.window_sampler.build_specs(
                [record], root=self.root, load_actions=self.load_actions
            )
        )

    def _window_for(self, index: int) -> WindowSpec:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(f"Sample index {index} is outside [0, {self._length})")
        position = bisect_right(self._window_starts, index) - 1
        if position < 0:
            raise IndexError(f"No manifest window maps to sample index {index}")
        local_index = index - self._window_starts[position]
        record_index = self._record_indices[position]
        windows = self._windows_for_record(record_index)
        if local_index >= len(windows):
            raise RuntimeError(
                f"Manifest index window count is stale for record {record_index}: "
                f"expected at least {local_index + 1}, found {len(windows)}"
            )
        return windows[local_index]

    def _load_frames(self, frame_files: Sequence[Path]) -> torch.Tensor:
        frames: list[torch.Tensor] = []
        for path in frame_files:
            try:
                with Image.open(path) as image:
                    frames.append(self.transform(image.convert("RGB")))
            except Exception as exc:
                raise RuntimeError(f"Failed to decode prepared frame: {path}") from exc
        return torch.stack(frames).to(dtype=torch.float32)

    def _load_action(
        self,
        record: WindowSpec,
        action_indices: tuple[int, ...] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, str | None]:
        if action_indices is None:
            return None, None, None
        action_path = record.folder / "actions.npy"
        if not action_path.is_file():
            return None, None, None
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        if actions.ndim == 1:
            actions = actions[:, None]
        if actions.ndim != 2:
            raise ValueError(f"Actions must be rank-1 or rank-2: {action_path}")
        if any(index < 0 or index >= actions.shape[0] for index in action_indices):
            raise IndexError(f"Action indices exceed action file: {action_path}")
        positions = list(action_indices)
        values = torch.from_numpy(
            np.asarray(actions[positions], dtype=np.float32).copy()
        )
        mask = torch.ones(len(action_indices), dtype=torch.bool)
        return values, mask, self.action_schema_name

    def load_all_frames(self, index: int) -> dict[str, Any]:
        """Load every RGB frame in the folder referenced by one window record."""

        record = self._window_for(index)
        frame_files = list_frame_files(record.folder)
        if len(frame_files) != record.frame_count:
            raise RuntimeError(
                f"Manifest frame_count={record.frame_count} does not match "
                f"{len(frame_files)} RGB frames in {record.folder}"
            )
        observations = self._load_frames(frame_files)
        frame_indices = []
        for position, path in enumerate(frame_files):
            values = _FRAME_NUMBER_PATTERN.findall(path.stem)
            frame_indices.append(int(values[-1]) if values else position)
        return {
            "input_kind": "rgb",
            "observations": observations,
            "actions": None,
            "action_mask": None,
            "action_schema": self.action_schema_name if self.load_actions else None,
            "video_id": record.video_id,
            "sequence_id": record.video_id,
            "sample_id": record.sample_id,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "metadata": dict(record.metadata),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._window_for(index)
        selection = self.window_sampler.select(record, sample_index=index)
        if len(selection.frame_indices) != self.seq_len:
            raise ValueError(
                f"Window sampler returned {len(selection.frame_indices)} frames; "
                f"expected {self.seq_len} for {record.sample_id}"
            )
        if any(
            frame_index < 0 or frame_index >= record.frame_count
            for frame_index in selection.frame_indices
        ):
            raise IndexError(f"Window indices exceed frame count: {record.sample_id}")
        frame_files = list_frame_files(record.folder)
        if len(frame_files) != record.frame_count:
            raise RuntimeError(
                f"Manifest frame_count={record.frame_count} does not match "
                f"{len(frame_files)} RGB frames in {record.folder}"
            )
        observations = self._load_frames(
            [frame_files[frame_index] for frame_index in selection.frame_indices]
        )
        if self.load_actions:
            actions, action_mask, action_schema = self._load_action(
                record, selection.action_indices
            )
        else:
            actions, action_mask, action_schema = None, None, None
        metadata = dict(record.metadata)
        metadata.update(selection.metadata)
        dataset_name = str(metadata.get("dataset") or "")
        frame_indices = torch.tensor(selection.frame_indices, dtype=torch.long)
        if self.load_actions:
            return RawActionWindow(
                observations=observations,
                actions=actions,
                sequence_id=record.video_id,
                frame_indices=frame_indices,
                dataset_name=dataset_name,
                action_mask=action_mask,
                action_schema=action_schema,
                metadata=metadata,
                sample_id=record.sample_id,
            )
        return PretrainingSample(
            observations=observations,
            sequence_id=record.video_id,
            frame_indices=frame_indices,
            dataset_name=dataset_name,
            metadata=metadata,
            sample_id=record.sample_id,
        )


def collate_prepared_batch(
    samples: Sequence[Mapping[str, Any]],
    *,
    include_actions: bool = False,
) -> dict[str, Any]:
    """Collate RGB samples, optionally retaining downstream action labels."""

    if not samples:
        raise ValueError("Cannot collate an empty prepared batch")
    if any(sample.get("input_kind") != "rgb" for sample in samples):
        raise ValueError("All prepared samples must contain raw RGB observations")
    try:
        observations = torch.stack([sample["observations"] for sample in samples])
        frame_indices = torch.stack([sample["frame_indices"] for sample in samples])
    except RuntimeError as exc:
        raise ValueError("Cannot stack prepared sample tensors") from exc

    result: dict[str, Any] = {
        "input_kind": "rgb",
        "observations": observations,
        "frame_indices": frame_indices,
        "video_ids": [str(sample["video_id"]) for sample in samples],
        "sequence_ids": [
            str(sample.get("sequence_id", sample["video_id"])) for sample in samples
        ],
        "sample_ids": [str(sample["sample_id"]) for sample in samples],
        "metadata": [dict(sample.get("metadata", {})) for sample in samples],
    }
    if not include_actions:
        return result

    values = [sample.get("actions") for sample in samples]
    masks = [sample.get("action_mask") for sample in samples]
    if all(value is None for value in values):
        result["actions"] = None
        result["action_mask"] = None
        result["action_schema"] = None
        return result
    if any(value is None or mask is None for value, mask in zip(values, masks, strict=True)):
        raise ValueError("A prepared batch cannot mix missing and present actions")
    schemas = {str(sample.get("action_schema") or "unspecified") for sample in samples}
    shapes = {tuple(value.shape) for value in values if value is not None}
    if len(schemas) != 1 or len(shapes) != 1:
        raise ValueError("Prepared batch action schemas or shapes differ")
    result["actions"] = torch.stack([value for value in values if value is not None])
    result["action_mask"] = torch.stack([mask for mask in masks if mask is not None])
    result["action_schema"] = next(iter(schemas))
    return result


__all__ = [
    "DATASET_INFO_FILENAME",
    "FRAME_EXTENSIONS",
    "FolderContext",
    "FolderRecord",
    "GenericWindowSampler",
    "MANIFEST_FILENAME",
    "MANIFEST_INDEX_FILENAME",
    "ManifestIndex",
    "PreparedFrameDataset",
    "READY_MARKER",
    "WindowSampler",
    "WindowSelection",
    "WindowSpec",
    "assign_random_splits",
    "build_manifest_index",
    "collate_prepared_batch",
    "folder_context",
    "list_frame_files",
    "normalize_split",
    "read_manifest",
    "validate_manifest",
    "validate_manifest_index",
    "write_manifest",
]
