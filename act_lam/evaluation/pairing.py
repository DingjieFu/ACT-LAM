"""Deterministic evaluation sample and source/target pair selection."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


@dataclass(frozen=True)
class Candidate:
    dataset: str
    split: str
    runtime_index: int
    folder: str
    window_index: int
    sample_id: str
    frame_indices: tuple[int, ...]
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "folder": self.folder,
            "window_index": self.window_index,
            "sample_id": self.sample_id,
            "frame_indices": list(self.frame_indices),
            "metadata": dict(self.metadata),
            "sampler": dict(self.metadata.get("sampler", {})),
        }


def selection_config(value: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalize the small selection configuration used by the runner."""

    raw = dict(value or {})
    strategy = str(raw.get("strategy", "explicit"))
    if strategy not in {"explicit", "sampled", "all"}:
        raise ValueError("selection.strategy must be explicit, sampled, or all")
    unit = str(raw.get("unit", "window"))
    if unit not in {"window", "folder", "pair"}:
        raise ValueError("selection.unit must be window, folder, or pair")
    count = raw.get("count")
    if count is not None and int(count) <= 0:
        raise ValueError("selection.count must be positive when provided")
    every_n = int(raw.get("every_n", 1))
    if every_n <= 0:
        raise ValueError("selection.every_n must be positive")
    items = raw.get("items", [])
    if items is None:
        items = []
    if not isinstance(items, list):
        raise TypeError("selection.items must be a list")
    return {
        "strategy": strategy,
        "unit": unit,
        "count": None if count is None else int(count),
        "every_n": every_n,
        "items": items,
    }


def _frame_indices(dataset: Any, index: int, record: Mapping[str, Any]) -> tuple[int, ...]:
    values = record.get("frame_indices")
    if values is not None:
        return tuple(int(value) for value in values)
    # RECON deliberately defers its validation-window indices to select().
    window = dataset._window_for(index)
    selection = dataset.window_sampler.select(window, sample_index=index)
    return tuple(int(value) for value in selection.frame_indices)


def iter_candidates(dataset: Any, dataset_name: str, split: str) -> Iterator[Candidate]:
    """Yield logical windows without retaining the full split in memory."""

    sampler = getattr(dataset, "window_sampler", None)
    sampler_fields = {
        "seq_len": getattr(dataset, "seq_len", None),
        "frame_skip": getattr(dataset, "frame_skip", None),
        "window_mode": getattr(dataset, "window_mode", None),
        "window_stride": getattr(dataset, "window_stride", None),
    }
    for name in (
        "min_dist_cat",
        "max_dist_cat",
        "goals_per_obs",
        "traj_stride",
        "context_size",
        "split",
        "window_stride",
    ):
        if sampler is not None and hasattr(sampler, name):
            sampler_fields[name] = getattr(sampler, name)
    sampler_fields = {
        key: value
        for key, value in sampler_fields.items()
        if value is not None and isinstance(value, (str, int, float, bool))
    }
    counters: dict[str, int] = {}
    found = False
    for index in range(len(dataset)):
        record = dataset.records[index]
        folder = str(record["folder"])
        window_index = counters.get(folder, 0)
        counters[folder] = window_index + 1
        metadata = dict(record.get("metadata", {}))
        metadata.update({"folder": folder, "window_index": window_index, "sampler": sampler_fields})
        found = True
        yield Candidate(
            dataset=str(dataset_name),
            split=str(split),
            runtime_index=index,
            folder=folder,
            window_index=window_index,
            sample_id=str(record.get("sample_id", f"{folder}-{window_index}")),
            frame_indices=_frame_indices(dataset, index, record),
            metadata=metadata,
        )
    if not found:
        raise ValueError(f"No evaluation windows available for {dataset_name}:{split}")


def enumerate_candidates(dataset: Any, dataset_name: str, split: str) -> list[Candidate]:
    """Materialize candidates for small, compatibility-oriented callers."""

    return list(iter_candidates(dataset, dataset_name, split))


def iter_folder_candidates(dataset: Any, dataset_name: str, split: str) -> Iterator[Candidate]:
    """Yield the first window for each folder without retaining all windows."""

    seen: set[str] = set()
    for candidate in iter_candidates(dataset, dataset_name, split):
        if candidate.folder in seen:
            continue
        seen.add(candidate.folder)
        yield candidate


def _one_per_folder(candidates: Sequence[Candidate]) -> list[Candidate]:
    result: list[Candidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.folder not in seen:
            result.append(candidate)
            seen.add(candidate.folder)
    return result


def select_candidates(
    candidates: Sequence[Candidate],
    config: Mapping[str, Any] | None,
    *,
    seed: int,
) -> list[Candidate]:
    options = selection_config(config)
    strategy = options["strategy"]
    unit = options["unit"]
    if strategy == "explicit":
        items = options["items"]
        if not items:
            raise ValueError("explicit selection requires non-empty selection.items")
        selected: list[Candidate] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise TypeError("explicit selection items must be mappings")
            sample_id = item.get("sample_id")
            folder = item.get("folder")
            window_index = item.get("window_index")
            match = next(
                (
                    candidate
                    for candidate in candidates
                    if (sample_id is not None and candidate.sample_id == str(sample_id))
                    or (
                        folder is not None
                        and candidate.folder == str(folder)
                        and (window_index is None or candidate.window_index == int(window_index))
                    )
                ),
                None,
            )
            if match is None:
                raise ValueError(f"Explicit evaluation item was not found: {dict(item)}")
            selected.append(match)
        return selected
    pool = _one_per_folder(candidates) if unit == "folder" else list(candidates)
    if strategy == "all":
        return pool[:: options["every_n"]]
    count = options["count"]
    if count is None:
        raise ValueError("sampled selection requires selection.count")
    if count > len(pool):
        raise ValueError(f"Requested {count} samples but only {len(pool)} are available")
    rng = random.Random(int(seed))
    return rng.sample(pool, count)


def _pair_record(pair_id: str, source: Candidate, target: Candidate, horizon: int, seed: int) -> dict[str, Any]:
    return {
        "pair_id": pair_id,
        "source": source.as_dict(),
        "target": target.as_dict(),
        "horizon": int(horizon),
        "seed": int(seed),
    }


def candidate_from_item(
    item: Mapping[str, Any],
    candidates: Mapping[tuple[str, str], Sequence[Candidate]],
) -> Candidate:
    dataset = str(item.get("dataset", ""))
    split = str(item.get("split", "validation"))
    pool = candidates.get((dataset, split), ())
    sample_id = item.get("sample_id")
    folder = item.get("folder")
    window_index = item.get("window_index")
    match = next(
        (
            candidate
            for candidate in pool
            if (sample_id is not None and candidate.sample_id == str(sample_id))
            or (
                folder is not None
                and candidate.folder == str(folder)
                and (window_index is None or candidate.window_index == int(window_index))
            )
        ),
        None,
    )
    if match is None:
        raise ValueError(f"Evaluation item was not found: {dict(item)}")
    return match


def build_pairs(
    sources: Iterable[Candidate],
    targets: Iterable[Candidate],
    *,
    count: int | None,
    horizon: int,
    seed: int,
    require_distinct_folder: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_pairs(
            sources,
            targets,
            count=count,
            horizon=horizon,
            seed=seed,
            require_distinct_folder=require_distinct_folder,
        )
    )


def iter_pairs(
    sources: Iterable[Candidate],
    targets: Iterable[Candidate],
    *,
    count: int | None,
    horizon: int,
    seed: int,
    require_distinct_folder: bool = True,
) -> Iterator[dict[str, Any]]:
    source_pool = _one_per_folder(list(sources))
    target_pool = _one_per_folder(list(targets))
    if not source_pool or not target_pool:
        raise ValueError("Cannot build pairs from an empty candidate set")
    rng = random.Random(int(seed))
    rng.shuffle(source_pool)
    rng.shuffle(target_pool)
    limit = count if count is not None else len(source_pool)
    if limit <= 0:
        raise ValueError("Pair count must be positive")
    for index in range(limit):
        source = source_pool[index % len(source_pool)]
        target = target_pool[index % len(target_pool)]
        if require_distinct_folder:
            alternatives = [
                item
                for item in target_pool
                if not (item.dataset == source.dataset and item.folder == source.folder)
            ]
            if not alternatives:
                raise ValueError("Pair generation requires at least two distinct folders")
            target = alternatives[index % len(alternatives)]
        yield _pair_record(f"pair_{index:06d}", source, target, horizon, seed)


def write_pairs(path: str | Path, pairs: Sequence[Mapping[str, Any]]) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(dict(pair), sort_keys=True) + "\n")
    return destination


def iter_pair_manifest(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path).expanduser()
    found = False
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, Mapping) or not value.get("source") or not value.get("target"):
                raise ValueError(f"Invalid pair manifest line {line_number}: {source}")
            found = True
            yield dict(value)
    if not found:
        raise ValueError(f"Pair manifest is empty: {source}")


def read_pairs(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_pair_manifest(path))


__all__ = [
    "Candidate",
    "build_pairs",
    "candidate_from_item",
    "enumerate_candidates",
    "iter_candidates",
    "iter_folder_candidates",
    "iter_pair_manifest",
    "iter_pairs",
    "read_pairs",
    "select_candidates",
    "selection_config",
    "write_pairs",
]
