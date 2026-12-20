"""Validated RGB frame-folder inputs for action-transfer evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import string
from typing import Any, Mapping

import torch
from PIL import Image
from torchvision import transforms


FRAME_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_FRAME_NUMBER_PATTERN = re.compile(r"\d+")


def list_frame_files(frames_dir: str | Path) -> list[Path]:
    """Return image files in deterministic numeric-name order."""

    directory = Path(frames_dir).expanduser()
    if not directory.is_dir():
        return []
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in FRAME_EXTENSIONS
    ]

    def sort_key(path: Path) -> tuple[int, int, str]:
        values = _FRAME_NUMBER_PATTERN.findall(path.stem)
        return (0, int(values[-1]), path.name) if values else (1, 0, path.name)

    return sorted(files, key=sort_key)


def available_frame_indices(frames_dir: str | Path) -> tuple[int, ...]:
    """Discover numeric frame indices without depending on a dataset module."""

    files = list_frame_files(frames_dir)
    if not files:
        raise FileNotFoundError(f"No RGB frames found in {frames_dir}")
    indices: list[int] = []
    for path in files:
        numbers = _FRAME_NUMBER_PATTERN.findall(path.stem)
        if not numbers:
            raise ValueError(
                f"Frame names must contain a numeric index, got {path.name}"
            )
        indices.append(int(numbers[-1]))
    if len(set(indices)) != len(indices):
        raise ValueError(f"Frame names in {frames_dir} contain duplicate indices")
    return tuple(indices)


def uniform_frame_indices(frame_count: int, sequence_length: int) -> tuple[int, ...]:
    """Return endpoint-excluded uniform positions used by ACT-LAM loaders."""

    if frame_count < 0 or sequence_length <= 0:
        raise ValueError("frame_count must be non-negative and sequence_length positive")
    if frame_count < sequence_length:
        raise ValueError(
            f"Video has fewer frames ({frame_count}) than requested "
            f"sequence_length ({sequence_length})"
        )
    return tuple(
        (position * frame_count) // sequence_length
        for position in range(sequence_length)
    )


def uniform_frame_indices_for_dir(
    frames_dir: str | Path,
    sequence_length: int,
) -> tuple[int, ...]:
    """Map uniform positions to the numeric names present in a frame folder."""

    values = available_frame_indices(frames_dir)
    positions = uniform_frame_indices(len(values), sequence_length)
    return tuple(values[position] for position in positions)


def _validate_pattern(pattern: str) -> None:
    try:
        fields = [
            field_name
            for _, field_name, _, _ in string.Formatter().parse(pattern)
            if field_name
        ]
    except ValueError as exc:
        raise ValueError(
            f"Invalid frame pattern {pattern!r}; expected an index field"
        ) from exc
    if fields != ["index"]:
        raise ValueError(
            f"Frame pattern {pattern!r} must contain exactly one {{index}} field"
        )


@dataclass(frozen=True)
class FrameSequenceRef:
    """A deterministic reference to frames addressed by numeric indices."""

    frames_dir: str | Path
    pattern: str = "img_{index:05d}.jpg"
    frame_indices: tuple[int, ...] | None = None
    start_frame: int = 0
    num_frames: int | None = None
    frame_stride: int = 1
    fps: float = 30.0
    color_space: str = "RGB"
    image_format: str = "jpg"

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames_dir", Path(self.frames_dir).expanduser())
        _validate_pattern(self.pattern)
        if self.color_space.upper() != "RGB":
            raise ValueError("Only RGB frame sequences are supported")
        if self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")
        if self.frame_stride <= 0:
            raise ValueError("frame_stride must be positive")
        if self.num_frames is not None and self.num_frames <= 0:
            raise ValueError("num_frames must be positive when provided")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.frame_indices is not None:
            indices = tuple(int(index) for index in self.frame_indices)
            if not indices or any(index < 0 for index in indices):
                raise ValueError("frame_indices must contain non-negative indices")
            if len(set(indices)) != len(indices):
                raise ValueError("frame_indices must not contain duplicates")
            object.__setattr__(self, "frame_indices", indices)

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        defaults: Mapping[str, Any] | None = None,
    ) -> "FrameSequenceRef":
        merged = dict(defaults or {})
        merged.update(value)
        if "frames_dir" not in merged:
            raise ValueError("Frame sequence requires frames_dir")
        indices = merged.get("frame_indices")
        if indices is not None:
            merged["frame_indices"] = tuple(int(index) for index in indices)
        return cls(**{key: merged[key] for key in cls.__dataclass_fields__ if key in merged})

    def indices(self) -> tuple[int, ...]:
        if self.frame_indices is not None:
            return self.frame_indices
        if self.num_frames is None:
            raise ValueError("Provide frame_indices or num_frames")
        return tuple(
            self.start_frame + offset * self.frame_stride
            for offset in range(self.num_frames)
        )

    def path_for(self, index: int) -> Path:
        try:
            relative = self.pattern.format(index=index)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(
                f"Invalid frame pattern {self.pattern!r}; expected an index field"
            ) from exc
        path = Path(relative)
        if path.is_absolute():
            raise ValueError("Frame pattern must resolve inside frames_dir")
        return self.frames_dir / path

    def load(self, *, resolution: tuple[int, int]) -> torch.Tensor:
        """Load frames as ``[T,3,H,W]`` float32 tensors in ``[0,1]``."""

        height, width = (int(resolution[0]), int(resolution[1]))
        if height <= 0 or width <= 0:
            raise ValueError("resolution must contain positive dimensions")
        indices = self.indices()
        transform = transforms.Compose(
            [transforms.Resize((height, width)), transforms.ToTensor()]
        )
        frames: list[torch.Tensor] = []
        for index in indices:
            path = self.path_for(index)
            if not path.is_file():
                raise FileNotFoundError(f"Frame index {index} does not exist: {path}")
            try:
                with Image.open(path) as image:
                    frames.append(transform(image.convert("RGB")))
            except Exception as exc:
                raise RuntimeError(f"Failed to decode RGB frame: {path}") from exc
        return torch.stack(frames, dim=0).to(dtype=torch.float32)

    def metadata(self) -> dict[str, Any]:
        return {
            "frames_dir": str(self.frames_dir),
            "pattern": self.pattern,
            "frame_indices": list(self.indices()),
            "fps": float(self.fps),
            "color_space": self.color_space.upper(),
            "image_format": self.image_format.lower(),
        }
