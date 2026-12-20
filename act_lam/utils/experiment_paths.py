"""Resolve LAM runs and their derived experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


_CHECKPOINT_NAMES = (
    "checkpoint_best.pt",
    "checkpoint_latest.pt",
    "adapted_lam_checkpoint_best.pt",
    "adapted_lam_checkpoint_latest.pt",
)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(value)).strip("._") or "run"


def _read_json(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, Mapping) else None


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve a checkpoint file from a file or a ACT-LAM run directory."""

    candidate = Path(path).expanduser()
    if candidate.is_dir():
        for name in _CHECKPOINT_NAMES:
            checkpoint = candidate / name
            if checkpoint.is_file():
                return checkpoint
        raise FileNotFoundError(
            "Checkpoint directory has no supported checkpoint file: "
            f"{candidate} (expected one of {_CHECKPOINT_NAMES})"
        )
    if not candidate.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {candidate}")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_checkpoint(path: Path) -> Path | None:
    """Read an explicit source checkpoint from child-artifact metadata."""

    provenance = _read_json(path.parent / "provenance.json") or {}
    value = provenance.get("base_lam_checkpoint")
    if value:
        return resolve_checkpoint(str(value))

    # Older adaptation runs wrote runtime.json but not provenance.json.
    runtime = _read_json(path.parent / "runtime.json") or {}
    value = runtime.get("checkpoint")
    if value and Path(str(value)).expanduser() != path:
        source = Path(str(value)).expanduser()
        if source.exists():
            return resolve_checkpoint(source)
    return None


def _training_root(path: Path) -> Path:
    """Find the nearest ordinary Hydra LAM run containing this checkpoint."""

    current = path.parent
    for ancestor in (current, *current.parents):
        if (ancestor / ".hydra" / "config.yaml").is_file():
            return ancestor
    return current


@dataclass(frozen=True)
class LamRunRef:
    """Identity of the base LAM run behind a checkpoint or child artifact."""

    root: Path
    training_run: str
    checkpoint: Path
    model_name: str | None
    checkpoint_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "training_run": self.training_run,
            "checkpoint": str(self.checkpoint),
            "model_name": self.model_name,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


def resolve_lam_run(
    checkpoint: str | Path,
    *,
    include_hash: bool = True,
    _seen: tuple[Path, ...] = (),
) -> LamRunRef:
    """Resolve a checkpoint to its base LAM run.

    Child artifacts must identify their base checkpoint in provenance.json or
    runtime.json. Ordinary top-level LAM runs are recognized by their Hydra
    directory. No directory name is interpreted as a base run when explicit
    child metadata is available.
    """

    resolved = resolve_checkpoint(checkpoint).resolve()
    if resolved in _seen:
        raise ValueError(f"Circular LAM provenance detected at {resolved}")
    source = _source_checkpoint(resolved)
    if source is not None and source.resolve() != resolved:
        return resolve_lam_run(
            source,
            include_hash=include_hash,
            _seen=(*_seen, resolved),
        )

    root = _training_root(resolved)
    runtime = _read_json(resolved.parent / "runtime.json") or {}
    model_name = runtime.get("model", {}).get("name") if isinstance(runtime.get("model"), Mapping) else None
    digest = _sha256(resolved) if include_hash else ""
    return LamRunRef(
        root=root,
        training_run=root.name,
        checkpoint=resolved,
        model_name=None if model_name is None else str(model_name),
        checkpoint_sha256=digest,
    )


def _unique_path(path: Path, base_name: str) -> Path:
    if not path.exists():
        return path
    index = 1
    while True:
        candidate = path.parent / f"{base_name}-{index:02d}"
        if not candidate.exists():
            return candidate
        index += 1


def resolve_child_run(
    checkpoint: str | Path,
    artifact_type: str,
    *,
    dataset: str | None = None,
    run_name: str | None = None,
) -> Path:
    """Return a unique default path for a LAM-dependent artifact."""

    source = resolve_lam_run(checkpoint, include_hash=False)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dataset_name = _slug(dataset or "data")
    if artifact_type == "evaluation":
        base_name = _slug(run_name or f"evaluation_{stamp}")
        target = source.root / "evaluation" / base_name
    elif artifact_type == "linear_probe":
        base_name = _slug(run_name or f"linear_probe_{dataset_name}_{stamp}")
        target = source.root / "evaluation" / base_name
    elif artifact_type == "action_adapter_warmup":
        base_name = _slug(run_name or f"action_adapter_warmup_{dataset_name}_{stamp}")
        target = source.root / base_name
    elif artifact_type == "adaptation":
        base_name = _slug(run_name or f"adaptation_{dataset_name}_{stamp}")
        target = source.root / base_name
    else:
        raise ValueError(f"Unsupported child artifact type: {artifact_type}")
    return _unique_path(target, base_name)


def build_run_metadata(
    checkpoint: str | Path,
    artifact_type: str,
    *,
    parent_artifacts: Mapping[str, str] | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    source = resolve_lam_run(checkpoint, include_hash=True)
    metadata = {
        "artifact_type": artifact_type,
        "base_lam_run": source.training_run,
        "base_lam_checkpoint": str(source.checkpoint),
        "base_lam_checkpoint_sha256": source.checkpoint_sha256,
        "parent_artifacts": dict(parent_artifacts or {}),
    }
    if model_name or source.model_name:
        metadata["model_name"] = model_name or source.model_name
    return metadata


def write_provenance(
    output_dir: str | Path,
    checkpoint: str | Path,
    artifact_type: str,
    *,
    parent_artifacts: Mapping[str, str] | None = None,
    model_name: str | None = None,
) -> Path:
    destination = Path(output_dir).expanduser() / "provenance.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            build_run_metadata(
                checkpoint,
                artifact_type,
                parent_artifacts=parent_artifacts,
                model_name=model_name,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


__all__ = [
    "LamRunRef",
    "build_run_metadata",
    "resolve_checkpoint",
    "resolve_child_run",
    "resolve_lam_run",
    "write_provenance",
]
