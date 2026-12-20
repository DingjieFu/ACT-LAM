"""SSv2 download, RGB preprocessing, and preparation plugin."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
from huggingface_hub import snapshot_download

from ..prepared_dataset import FRAME_EXTENSIONS, list_frame_files, write_manifest


VIDEO_EXTENSIONS = {".webm", ".mp4", ".avi", ".mkv"}
SSV2_REPO = "morpheushoc/something-something-v2"
SSV2_LICENSE = (
    "https://huggingface.co/datasets/morpheushoc/something-something-v2/"
    "blob/main/jester_something_something_exercise_research_license_revised_final_qti_28jul2022.pdf"
)
SSV2_LABEL_FILES = ("train.json", "validation.json", "test.json")


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    frame_count: int


def _sync_ssv2_labels(repository: Path, dataset_root: Path) -> None:
    labels = dataset_root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    for name in SSV2_LABEL_FILES:
        source = repository / name
        if source.is_file():
            shutil.copy2(source, labels / name)


def _extract_split_archive(parts: list[Path], destination: Path) -> None:
    marker = destination / ".complete"
    if marker.is_file():
        return
    indices = [int(path.name.rsplit("-", 1)[1]) for path in parts]
    if indices != list(range(len(indices))):
        raise RuntimeError(f"SSv2 archive parts are incomplete: {indices}")
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    process = subprocess.Popen(
        [
            "tar",
            "--extract",
            "--gzip",
            "--file=-",
            "--no-same-owner",
            "--directory",
            str(temporary),
        ],
        stdin=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, process.stdin, length=8 * 1024 * 1024)
        process.stdin.close()
        return_code = process.wait()
        if return_code:
            raise RuntimeError(f"tar failed with exit code {return_code}")
        (temporary / ".complete").write_text("ok\n", encoding="ascii")
        shutil.rmtree(destination, ignore_errors=True)
        os.replace(temporary, destination)
    except Exception:
        process.kill()
        process.wait()
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def download_ssv2(
    data_root: str | Path,
    *,
    accept_license: bool = True,
    workers: int = 8,
) -> dict[str, Any]:
    """Download SSv2 source archives and annotations without decoding frames."""

    if not accept_license:
        raise PermissionError(
            f"Review the SSv2 dataset license at {SSV2_LICENSE} and pass --accept-license"
        )
    dataset_root = Path(data_root).expanduser() / "ssv2"
    repository = dataset_root / ".source" / "repository"
    videos = dataset_root / ".source" / "videos"
    required_annotations = tuple(repository / name for name in SSV2_LABEL_FILES)
    if all(path.is_file() for path in required_annotations) and (videos / ".complete").is_file():
        _sync_ssv2_labels(repository, dataset_root)
        return {
            "dataset": "ssv2",
            "root": str(dataset_root),
            "status": "source_ready",
            "reason": "source archive and annotations already exist",
        }

    snapshot_download(
        repo_id=SSV2_REPO,
        repo_type="dataset",
        local_dir=repository,
        allow_patterns=[
            "videos/20bn-something-something-v2-*",
            "train.json",
            "validation.json",
            "test.json",
            "test-answers.csv",
            "labels.json",
            "*.pdf",
        ],
        max_workers=workers,
    )
    parts = sorted((repository / "videos").glob("20bn-something-something-v2-*"))
    if not parts:
        raise RuntimeError(f"No SSv2 archive parts were downloaded from {SSV2_REPO}")
    _extract_split_archive(parts, videos)
    _sync_ssv2_labels(repository, dataset_root)
    return {
        "dataset": "ssv2",
        "root": str(dataset_root),
        "status": "source_ready",
        "videos": str(videos),
    }


def load_annotation_ids(
    annotations_file: str | Path,
    sample_downsample_rate: int = 1,
) -> list[str]:
    path = Path(annotations_file)
    if not path.is_file():
        raise FileNotFoundError(f"SSv2 annotation file does not exist: {path}")
    if sample_downsample_rate <= 0:
        raise ValueError("sample_downsample_rate must be positive")
    with path.open("r", encoding="utf-8") as handle:
        samples = json.load(handle)
    if not isinstance(samples, list):
        raise ValueError(f"SSv2 annotations must be a JSON list: {path}")
    video_ids: list[str] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or "id" not in sample:
            raise ValueError(f"Annotation entry {index} has no 'id': {path}")
        video_ids.append(str(sample["id"]))
    return video_ids[::sample_downsample_rate]


def find_available_videos(
    frame_root: str | Path,
    annotations_file: str | Path,
    sample_downsample_rate: int = 1,
) -> tuple[list[VideoRecord], dict[str, int]]:
    root = Path(frame_root)
    records: list[VideoRecord] = []
    skipped = {"missing": 0, "invalid_metadata": 0, "empty": 0}
    for video_id in load_annotation_ids(annotations_file, sample_downsample_rate):
        folder = root / video_id
        metadata_path = folder / "metadata.json"
        if not folder.is_dir() or not (folder / ".complete").is_file():
            skipped["missing"] += 1
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            source_count = int(metadata["source_frame_count"])
            extracted_count = int(metadata["extracted_frame_count"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            skipped["invalid_metadata"] += 1
            continue
        if source_count != extracted_count:
            skipped["invalid_metadata"] += 1
            continue
        frame_count = extracted_count
        if frame_count <= 0:
            skipped["empty"] += 1
            continue
        records.append(VideoRecord(video_id=video_id, frame_count=frame_count))
    return records, skipped


@dataclass(frozen=True)
class ExtractionResult:
    video_id: str
    status: str
    frame_count: int
    error: str | None = None


def validate_extracted_video(destination: str | Path) -> bool:
    """Validate one SSv2 frame directory before allowing it to be skipped."""

    directory = Path(destination)
    marker = directory / ".complete"
    metadata_path = directory / "metadata.json"
    if not marker.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = int(metadata["source_frame_count"])
        extracted = int(metadata["extracted_frame_count"])
        if expected <= 0 or extracted != expected:
            return False
        frame_files = list_frame_files(directory)
        expected_names = [f"img_{index:05d}.jpg" for index in range(1, expected + 1)]
        if [path.name for path in frame_files] != expected_names:
            return False
        if any(path.stat().st_size <= 0 for path in frame_files):
            return False
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False
    return True


def extract_video(
    video_path: str | Path,
    frame_root: str | Path,
    *,
    overwrite: bool = False,
    capture_factory: Callable[[str], Any] = cv2.VideoCapture,
) -> ExtractionResult:
    """Decode one source video into an atomic, validated frame directory."""

    source = Path(video_path)
    root = Path(frame_root)
    video_id = source.stem
    destination = root / video_id
    if not overwrite and validate_extracted_video(destination):
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        return ExtractionResult(video_id, "skipped", int(metadata["source_frame_count"]))
    if destination.exists():
        shutil.rmtree(destination)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{video_id}.tmp-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    capture = capture_factory(str(source))
    if not capture.isOpened():
        shutil.rmtree(temporary, ignore_errors=True)
        return ExtractionResult(video_id, "failed", 0, "video decoder could not open input")
    frame_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_count += 1
            output = temporary / f"img_{frame_count:05d}.jpg"
            if not cv2.imwrite(str(output), frame):
                raise RuntimeError(f"failed to write frame {output}")
        if frame_count == 0:
            raise RuntimeError("video decoder returned no frames")
        (temporary / "metadata.json").write_text(
            json.dumps(
                {
                    "video_id": video_id,
                    "sequence_id": video_id,
                    "source_frame_count": frame_count,
                    "extracted_frame_count": frame_count,
                    "status": "complete",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (temporary / ".complete").write_text("ok\n", encoding="ascii")
        os.replace(temporary, destination)
        return ExtractionResult(video_id, "extracted", frame_count)
    except Exception as exc:
        shutil.rmtree(temporary, ignore_errors=True)
        return ExtractionResult(video_id, "failed", frame_count, str(exc))
    finally:
        capture.release()


def discover_videos(videos_dir: str | Path) -> list[Path]:
    root = Path(videos_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Video directory does not exist: {root}")
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def _extract_worker(arguments: tuple[str, str, bool]) -> ExtractionResult:
    video, frame_root, overwrite = arguments
    return extract_video(video, frame_root, overwrite=overwrite)


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _finalize_ssv2(output: Path, *, num_shards: int) -> dict[str, Any]:
    """Merge shard reports once every shard has completed successfully."""

    lock_path = output / ".prepare-finalize.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        part_paths = [
            output / f"prepare-report.part-{shard:04d}.json"
            for shard in range(num_shards)
        ]
        if not all(path.is_file() for path in part_paths):
            return {"status": "partial", "missing_shards": [str(path) for path in part_paths if not path.is_file()]}

        reports = [json.loads(path.read_text(encoding="utf-8")) for path in part_paths]
        failures = [
            item
            for report in reports
            for item in report.get("extraction", [])
            if item.get("status") == "failed"
        ]
        if failures:
            return {"status": "failed", "failed": failures}

        labels = output / "labels"
        labels.mkdir(parents=True, exist_ok=True)
        for filename in SSV2_LABEL_FILES:
            source = output / ".source" / "repository" / filename
            if source.is_file():
                shutil.copy2(source, labels / filename)
        merged = {
            "videos_discovered": sum(int(report.get("videos_assigned", 0)) for report in reports),
            "extraction": [item for report in reports for item in report.get("extraction", [])],
            "num_shards": num_shards,
        }
        _write_json_atomic(output / "prepare-report.json", merged)
        (output / ".processed.complete.tmp").write_text("ok\n", encoding="ascii")
        os.replace(output / ".processed.complete.tmp", output / ".processed.complete")
        return {"status": "prepared", "report": str(output / "prepare-report.json")}


def prepare_ssv2(
    videos_dir: str | Path,
    output_root: str | Path,
    *,
    frames_root: str | Path | None = None,
    train_annotations: str | Path,
    val_annotations: str | Path,
    workers: int,
    overwrite: bool,
    shard_index: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    """Extract one deterministic video shard and update its preparation report."""

    del train_annotations, val_annotations
    if workers <= 0:
        raise ValueError("workers must be positive")
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    output = Path(output_root)
    frames_root = Path(frames_root).expanduser() if frames_root is not None else output / "frames"
    try:
        frames_root.relative_to(output)
    except ValueError as exc:
        raise ValueError("SSv2 frames_root must be inside the dataset root") from exc
    frames_root.mkdir(parents=True, exist_ok=True)
    all_videos = discover_videos(videos_dir)
    videos = all_videos[shard_index::num_shards]
    if overwrite and num_shards == 1:
        (output / ".processed.complete").unlink(missing_ok=True)
    arguments = [(str(path), str(frames_root), overwrite) for path in videos]
    if workers <= 1:
        results = [_extract_worker(item) for item in arguments]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_extract_worker, item) for item in arguments]
            results = [future.result() for future in as_completed(futures)]

    report = {
        "videos_discovered": len(all_videos),
        "videos_assigned": len(videos),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "extraction": [asdict(result) for result in sorted(results, key=lambda item: item.video_id)],
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / f"prepare-report.part-{shard_index:04d}.json", report)
    finalized = _finalize_ssv2(output, num_shards=num_shards)
    return {**report, "finalization": finalized}


def finalize_ssv2_manifest(
    dataset_root: str | Path,
    *,
    frames_root: str | Path | None = None,
    train_sample_downsample_rate: int = 1,
    val_sample_downsample_rate: int = 10,
    test_sample_downsample_rate: int = 1,
    splits: Sequence[str] = ("train", "validation", "test"),
    seq_len: int | None = None,
) -> dict[str, Any]:
    """Index existing SSv2 frame folders into a folder-level manifest."""

    del seq_len
    root = Path(dataset_root).expanduser()
    frames_root = Path(frames_root).expanduser() if frames_root is not None else root / "frames"
    try:
        frames_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("SSv2 frames_root must be inside the dataset root") from exc
    annotation_paths = {
        "train": root / "labels" / "train.json",
        "validation": root / "labels" / "validation.json",
        "test": root / "labels" / "test.json",
    }
    rates = {
        "train": int(train_sample_downsample_rate),
        "validation": int(val_sample_downsample_rate),
        "test": int(test_sample_downsample_rate),
    }
    records: list[dict[str, Any]] = []
    skipped: dict[str, Any] = {}
    for requested_split in splits:
        split = "validation" if requested_split == "val" else str(requested_split)
        if split not in annotation_paths:
            raise ValueError(f"Unsupported SSv2 split: {requested_split!r}")
        annotation_path = annotation_paths[split]
        video_records, split_skipped = find_available_videos(
            frames_root,
            annotation_path,
            sample_downsample_rate=rates[split],
        )
        skipped[split] = split_skipped
        for video in video_records:
            records.append(
                {
                    "folder": (frames_root / video.video_id).relative_to(root).as_posix(),
                    "split": split,
                    "frame_count": int(video.frame_count),
                }
            )
    manifest = write_manifest(
        root,
        records,
        dataset_info={
            "dataset": "ssv2",
            "available_splits": sorted({record["split"] for record in records}),
            "manifest_kind": "folder",
            "action_storage": "none",
            "skipped": skipped,
        },
    )
    return {"dataset": "ssv2", "status": "finalized", "manifest": str(manifest), "records": len(records)}


class _SSV2Plugin:
    name = "ssv2"
    aliases: tuple[str, ...] = ()
    window_sampler_factory = None

    def download(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return download_ssv2(
            data_root,
            accept_license=bool(kwargs.get("accept_license", True)),
            workers=int(kwargs.get("workers", 8)),
        )

    def extract(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        dataset_root = Path(data_root).expanduser() / "ssv2"
        return prepare_ssv2(
            dataset_root / ".source" / "videos",
            dataset_root,
            frames_root=kwargs.get("frames_root"),
            train_annotations=dataset_root / "labels" / "train.json",
            val_annotations=dataset_root / "labels" / "validation.json",
            workers=int(kwargs.get("workers", 8)),
            overwrite=bool(kwargs.get("overwrite", False)),
            shard_index=int(kwargs.get("shard_index", 0)),
            num_shards=int(kwargs.get("num_shards", 1)),
        )

    def finalize(self, data_root: str | Path, **kwargs: Any) -> Mapping[str, Any]:
        return finalize_ssv2_manifest(
            Path(data_root) / "ssv2",
            frames_root=kwargs.get("frames_root"),
            seq_len=int(kwargs.get("seq_len", 16)),
            train_sample_downsample_rate=int(
                kwargs.get("train_sample_downsample_rate", 1)
            ),
            val_sample_downsample_rate=int(
                kwargs.get("val_sample_downsample_rate", 10)
            ),
            test_sample_downsample_rate=int(
                kwargs.get("test_sample_downsample_rate", 1)
            ),
            splits=tuple(
                kwargs.get("manifest_splits", ("train", "validation", "test"))
            ),
        )

    def validate(self, data_root: str | Path, **_: Any) -> Mapping[str, Any]:
        from ..prepared_dataset import read_manifest

        records = read_manifest(Path(data_root) / "ssv2", check_files=True)
        return {"dataset": self.name, "status": "ready", "records": len(records)}


SSV2_PLUGIN = _SSV2Plugin()
PLUGIN = SSV2_PLUGIN
