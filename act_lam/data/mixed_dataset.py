from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset, Sampler

class MixedDataset(Dataset[dict[str, Any]]):
    def __init__(self, datasets: Sequence[Dataset]) -> None:
        if not datasets:
            raise ValueError("MixedDataset requires at least one dataset")
        self.datasets = list(datasets)
        self.dataset_lengths = [len(dataset) for dataset in self.datasets]

    def __len__(self) -> int:
        return sum(self.dataset_lengths)

    def __getitem__(self, index: tuple[int, int]) -> dict[str, Any]:
        dataset_index, sample_index = index
        sample = dict(self.datasets[dataset_index][sample_index])
        sample["dataset_idx"] = dataset_index
        return sample


def _batch_allocations(ratios: Sequence[float], batch_size: int) -> list[int]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not ratios or any(ratio <= 0 for ratio in ratios):
        raise ValueError("all dataset ratios must be positive")
    if batch_size < len(ratios):
        raise ValueError("batch_size must be at least the number of active datasets")
    total = float(sum(ratios))
    remaining = batch_size - len(ratios)
    exact = [remaining * ratio / total for ratio in ratios]
    counts = [1 + int(math.floor(value)) for value in exact]
    leftover = batch_size - sum(counts)
    order = sorted(
        range(len(ratios)),
        key=lambda index: exact[index] - math.floor(exact[index]),
        reverse=True,
    )
    for index in order[:leftover]:
        counts[index] += 1
    return counts


class MixedBatchSampler(Sampler[list[tuple[int, int]]]):
    def __init__(
        self,
        dataset_lengths: Sequence[int],
        ratios: Sequence[float],
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        if len(dataset_lengths) != len(ratios):
            raise ValueError("dataset_lengths and ratios must have the same length")
        if any(length <= 0 for length in dataset_lengths):
            raise ValueError("all datasets must contain at least one sample")
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        self.dataset_lengths = list(dataset_lengths)
        self.counts = _batch_allocations(ratios, batch_size)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        global_num_batches = min(
            length // count
            for length, count in zip(self.dataset_lengths, self.counts)
        )
        self.num_batches = global_num_batches // num_replicas
        self.start_batch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.start_batch = 0

    def set_start_batch(self, batch: int) -> None:
        if not 0 <= batch <= self.num_batches:
            raise ValueError(f"start batch must be in [0, {self.num_batches}]")
        self.start_batch = int(batch)

    def __len__(self) -> int:
        return self.num_batches - self.start_batch

    def __iter__(self):
        random_generator = random.Random(self.seed + self.epoch)
        pools: list[list[int]] = []
        positions = [0] * len(self.dataset_lengths)
        for length in self.dataset_lengths:
            pool = list(range(length))
            if self.shuffle:
                random_generator.shuffle(pool)
            pools.append(pool)

        local_batch_index = 0
        for global_batch_index in range(self.num_batches * self.num_replicas):
            batch: list[tuple[int, int]] = []
            for dataset_index, count in enumerate(self.counts):
                start = positions[dataset_index]
                stop = start + count
                batch.extend(
                    (dataset_index, sample_index)
                    for sample_index in pools[dataset_index][start:stop]
                )
                positions[dataset_index] = stop
            if self.shuffle:
                random_generator.shuffle(batch)
            if global_batch_index % self.num_replicas == self.rank:
                if local_batch_index >= self.start_batch:
                    yield batch
                local_batch_index += 1


def collate_mixed_batch(
    samples: Sequence[Mapping[str, Any]],
    *,
    include_actions: bool = False,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    if any(sample.get("input_kind") != "rgb" for sample in samples):
        raise ValueError("All samples must contain raw RGB observations")
    result: dict[str, Any] = {
        "input_kind": "rgb",
        "dataset_indices": torch.tensor(
            [int(sample["dataset_idx"]) for sample in samples], dtype=torch.long
        ),
        "video_ids": [str(sample["video_id"]) for sample in samples],
        "sequence_ids": [
            str(sample.get("sequence_id", sample["video_id"])) for sample in samples
        ],
        "frame_indices": torch.stack([sample["frame_indices"] for sample in samples]),
    }
    try:
        result["observations"] = torch.stack([sample["observations"] for sample in samples])
    except RuntimeError as exc:
        raise ValueError("Cannot stack observations; sample shapes differ") from exc
    if not include_actions:
        return result

    action_values = [sample.get("actions") for sample in samples]
    action_masks = [sample.get("action_mask") for sample in samples]
    action_groups: dict[str, dict[str, Any]] = {}
    for sample_index, (value, mask) in enumerate(zip(action_values, action_masks, strict=True)):
        if value is None:
            continue
        if mask is None:
            raise ValueError("A sample with actions must also provide action_mask")
        schema = str(samples[sample_index].get("action_schema") or "unspecified")
        action_groups.setdefault(schema, {"indices": [], "values": [], "masks": []})
        action_groups[schema]["indices"].append(sample_index)
        action_groups[schema]["values"].append(value)
        action_groups[schema]["masks"].append(mask)
    for schema, group in action_groups.items():
        shapes = {tuple(value.shape) for value in group["values"]}
        if len(shapes) != 1:
            raise ValueError(f"Action shapes differ within schema {schema!r}")
        group["sample_indices"] = torch.tensor(group.pop("indices"), dtype=torch.long)
        group["actions"] = torch.stack(group.pop("values"))
        group["action_mask"] = torch.stack(group.pop("masks"))
    result["action_groups"] = action_groups
    if (
        all(value is not None for value in action_values)
        and len({tuple(value.shape) for value in action_values if value is not None}) == 1
        and len({str(sample.get("action_schema") or "unspecified") for sample in samples}) == 1
    ):
        result["actions"] = torch.stack(action_values)
        result["action_mask"] = torch.stack(action_masks)
    else:
        # SSv2 has no action labels. Mixed LAM training must not fabricate
        # labels for those samples; RT-1-only loaders still return tensors.
        result["actions"] = None
        result["action_mask"] = None
    return result
