"""Evaluate a frozen encoder-decoder without constructing a LAM model."""

from __future__ import annotations

import json
import math
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.data import build_dataset_runtime
from act_lam.data.prepared_dataset import collate_prepared_batch
from act_lam.evaluation.metrics import FrameMetricSuite
from act_lam.models.representation import build_representation


class _RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.square_total = 0.0

    def update(self, values: Iterable[float | None]) -> None:
        for value in values:
            if value is None or not math.isfinite(float(value)):
                continue
            numeric = float(value)
            self.count += 1
            self.total += numeric
            self.square_total += numeric * numeric

    def finish(self) -> dict[str, float | int | None]:
        if self.count == 0:
            return {"count": 0, "mean": None, "std": None}
        mean = self.total / self.count
        variance = max(self.square_total / self.count - mean * mean, 0.0)
        return {"count": self.count, "mean": mean, "std": math.sqrt(variance)}


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _device(value: Any) -> torch.device:
    requested = str(value or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(requested)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("representation evaluation requested CUDA but CUDA is unavailable")
    return result


def _autocast(device: torch.device, precision: str):
    precision = str(precision).lower()
    if precision == "fp32" or device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError("representation_evaluation.precision must be fp32, bf16, or fp16")


def _metric_names(values: Any) -> tuple[str, ...]:
    if values is None:
        return ("rgb.psnr", "rgb.ssim", "rgb.lpips")
    if not isinstance(values, (list, tuple)):
        raise TypeError("representation_evaluation.metrics must be a list")
    aliases = {"psnr": "rgb.psnr", "ssim": "rgb.ssim", "lpips": "rgb.lpips"}
    names = tuple(aliases.get(str(value), str(value)) for value in values)
    if any(not name.startswith("rgb.") for name in names):
        raise ValueError("representation metrics must be rgb.psnr, rgb.ssim, or rgb.lpips")
    return names


def _json_value(value: Any) -> float | int | str | None:
    if value is None:
        return None
    if isinstance(value, (float, int)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return str(value)


def _resize_target(target: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    if tuple(target.shape[-2:]) == shape:
        return target
    batch, length = target.shape[:2]
    resized = F.interpolate(
        target.reshape(batch * length, *target.shape[2:]),
        size=shape,
        mode="bilinear",
        align_corners=False,
    )
    return resized.reshape(batch, length, *resized.shape[1:])


def _reconstruct(
    representation: Any,
    observations: torch.Tensor,
    chunk_size: int,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    if chunk_size <= 0:
        raise ValueError("representation_evaluation.chunk_size must be positive")
    decoded_chunks: list[torch.Tensor] = []
    for chunk in observations.split(chunk_size, dim=1):
        with _autocast(device, precision):
            states = representation.encode_video(chunk.to(device, non_blocking=True))
            decoded = representation.decode_video(states)
        decoded_chunks.append(decoded.float().clamp(0.0, 1.0).cpu())
    return torch.cat(decoded_chunks, dim=1)


def _output_dir(cfg: Mapping[str, Any], dataset: str, split: str) -> Path:
    evaluation = _mapping(cfg.get("representation_evaluation", {}), "representation_evaluation")
    explicit = evaluation.get("output_dir")
    if explicit not in (None, "", "null"):
        return Path(str(explicit)).expanduser()
    paths = _mapping(cfg.get("paths", {}), "paths")
    root = Path(str(evaluation.get("output_root") or paths.get("experiment_root"))).expanduser()
    name = f"{dataset}_{split}_{datetime.now():%Y%m%d-%H%M%S}"
    output = root / name
    suffix = 1
    while output.exists():
        output = root / f"{name}-{suffix:02d}"
        suffix += 1
    return output


@torch.inference_mode()
def run(cfg: DictConfig) -> Path:
    config = OmegaConf.to_container(cfg, resolve=True)
    config = _mapping(config, "config")
    evaluation = _mapping(config.get("representation_evaluation", {}), "representation_evaluation")
    data = _mapping(config.get("data"), "data")
    dataset_name = str(evaluation.get("dataset", "ssv2"))
    split = str(evaluation.get("split", "validation"))
    seed = int(evaluation.get("seed", config.get("seed", 42)))
    device = _device(evaluation.get("device", "auto"))
    precision = str(evaluation.get("precision", "fp32")).lower()
    if device.type == "cuda":
        torch.cuda.set_device(device)

    representation = build_representation(cfg, device, rank=0, need_decoder=True).eval()
    if not representation.rgb_visualization_available:
        raise RuntimeError("Feature representation requires a decoder for this baseline")

    seq_len = int(data.get("seq_len", 16))
    image_size = int(data.get("image_size", 256))
    dataset = build_dataset_runtime(
        data,
        dataset_name,
        split=split,
        seq_len=seq_len,
        image_size=image_size,
        seed=seed,
        preparation_seed=int(config.get("seed", 42)),
    )
    workers = int(evaluation.get("num_workers", data.get("num_workers", 0)))
    batch_size = int(evaluation.get("batch_size", data.get("val_batch_size", 8)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=bool(data.get("pin_memory", True)),
        persistent_workers=workers > 0,
        collate_fn=collate_prepared_batch,
    )

    metric_names = _metric_names(evaluation.get("metrics"))
    metric_suite = FrameMetricSuite(
        device,
        metric_names,
        lpips_cache_dir=_mapping(config.get("paths", {}), "paths").get("model_root"),
    )
    output_dir = _output_dir(config, dataset_name, split)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
    stats = {name: _RunningStats() for name in metric_names}
    sample_count = 0
    frame_count = 0
    metric_metadata: dict[str, Any] | None = None
    max_samples = evaluation.get("max_samples")
    max_samples = None if max_samples in (None, "null") else int(max_samples)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for batch in loader:
            observations = batch["observations"].float()
            decoded = _reconstruct(
                representation,
                observations,
                int(evaluation.get("chunk_size", 8)),
                device,
                precision,
            )
            target = _resize_target(observations, tuple(decoded.shape[-2:]))
            for index, sample_id in enumerate(batch["sample_ids"]):
                if decoded.shape[1] < 2:
                    raise RuntimeError(
                        "Representation evaluation requires at least two frames "
                        "to exclude the initial frame"
                    )
                # Match self-rollout metrics: the initial observation is the
                # provided context, so only future frames are compared.
                predicted_future = decoded[index, 1:]
                target_future = target[index, 1:]
                compared = metric_suite.compare(predicted_future, target_future)
                if metric_metadata is None:
                    metric_metadata = dict(compared.get("metadata", {}))
                per_frame = compared.get("per_frame", {})
                sample_metrics: dict[str, float | None] = {}
                for name in metric_names:
                    values = per_frame.get(name, [])
                    normalized = [_json_value(value) for value in values]
                    stats[name].update(normalized)
                    valid = [float(value) for value in normalized if isinstance(value, (int, float))]
                    sample_metrics[name] = sum(valid) / len(valid) if valid else None
                result = {
                    "dataset": dataset_name,
                    "split": split,
                    "sample_id": str(sample_id),
                    "frame_indices": batch["frame_indices"][index].tolist(),
                    "metric_frame_indices": batch["frame_indices"][index][1:].tolist(),
                    "frame_count": int(predicted_future.shape[0]),
                    "metrics": sample_metrics,
                }
                handle.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
                sample_count += 1
                frame_count += int(predicted_future.shape[0])
                if max_samples is not None and sample_count >= max_samples:
                    break
            if max_samples is not None and sample_count >= max_samples:
                break

    summary = {
        "task": "representation_reconstruction",
        "dataset": dataset_name,
        "split": split,
        "sample_count": sample_count,
        "frame_count": frame_count,
        "metrics": {name: stats[name].finish() for name in metric_names},
        "metric_metadata": metric_metadata or {},
        "representation": representation.metadata(),
        "precision": precision,
        "device": str(device),
        "encoder": str(_mapping(config.get("encoder", {}), "encoder").get("_target_", "unknown")),
        "decoder": str(_mapping(config.get("decoder", {}), "decoder").get("_target_", "unknown")),
        "config": "config.yaml",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output_dir


@hydra.main(
    config_path="../../configs",
    config_name="evaluation/representation",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    output_dir = run(cfg)
    print(f"representation_evaluation_output={output_dir}")


if __name__ == "__main__":
    main()
