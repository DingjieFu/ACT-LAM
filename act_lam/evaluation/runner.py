"""Unified qualitative and quantitative evaluation runner."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from datetime import datetime
from numbers import Number
from pathlib import Path
from typing import Any, Mapping

import cv2
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from act_lam.models.interface import RolloutOutput

from .common import (
    create_accelerator,
    decode_states,
    encode_states,
    load_runtime,
    resolve_checkpoint,
)
from .metrics import FrameMetricSuite, state_mse_per_step
from .pairing import (
    Candidate,
    iter_candidates,
    iter_folder_candidates,
    iter_pair_manifest,
    iter_pairs,
    selection_config,
)
from act_lam.utils.experiment_paths import resolve_lam_run


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _model_metadata(payload: Mapping[str, Any], checkpoint_path: Path) -> dict[str, Any]:
    model = payload.get("model", {})
    model = dict(model) if isinstance(model, Mapping) else {}
    source = resolve_lam_run(checkpoint_path)
    return {
        "name": str(model.get("name", "unknown")),
        "params": dict(model.get("params", {}))
        if isinstance(model.get("params", {}), Mapping)
        else {},
        "checkpoint_file": checkpoint_path.name,
        "training_run": source.training_run,
        "checkpoint": str(checkpoint_path),
        "source_lam": source.as_dict(),
    }


def resolve_evaluation_output(
    config: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    payload: Mapping[str, Any],
    checkpoint_path: Path,
    *,
    task: str,
    mode: str,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a unique output directory and its reproducibility metadata."""

    model = _model_metadata(payload, checkpoint_path)
    explicit_output = evaluation.get("output_dir")
    if explicit_output not in (None, "", "null"):
        output_root = Path(str(explicit_output)).expanduser()
        run_name = output_root.name
        auto_named = False
    else:
        paths = config.get("paths", {})
        paths = paths if isinstance(paths, Mapping) else {}
        root_value = evaluation.get("output_root") or paths.get("experiment_root")
        source = resolve_lam_run(checkpoint_path, include_hash=False)
        if root_value:
            root = Path(str(root_value)).expanduser()
            # Accept the old ``.../evaluation`` value while keeping the new
            # default anchored at the source LAM run.
            if root.name == "evaluation":
                root = root.parent
            training_root = root / _safe_slug(model["training_run"])
        else:
            training_root = source.root
        configured_name = evaluation.get("run_name")
        if configured_name not in (None, "", "null"):
            base_name = _safe_slug(str(configured_name))
            output_root = training_root / "evaluation" / base_name
            auto_named = False
        else:
            # Keep the path readable: the training run identifies the model
            # checkpoint, while the leaf only identifies this evaluation.
            base_name = _safe_slug(
                f"{task}_{mode}_{datetime.now():%Y%m%d-%H%M%S}"
            )
            output_root = training_root / "evaluation" / base_name
            auto_named = True
        suffix = 1
        while output_root.exists():
            parent = output_root.parent
            output_root = parent / f"{base_name}-{suffix:02d}"
            suffix += 1
        run_name = output_root.name
    return output_root, {
        "run_name": run_name,
        "auto_named": auto_named,
        "model": model,
        "source_lam": model["source_lam"],
        "task": task,
        "mode": mode,
        "output_dir": str(output_root),
    }


def _save_strip(frames: torch.Tensor, path: Path) -> None:
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected RGB frames [T,3,H,W], got {tuple(frames.shape)}")
    strip = torch.cat([frame for frame in frames.float().clamp(0.0, 1.0)], dim=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (strip.permute(1, 2, 0).mul(255).round().byte().numpy())
    Image.fromarray(array, mode="RGB").save(path)


def _write_video(frames: torch.Tensor, path: Path, fps: float = 12.0) -> None:
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected RGB frames [T,3,H,W], got {tuple(frames.shape)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = int(frames.shape[2]), int(frames.shape[3])
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {path}")
    try:
        for frame in frames:
            array = (frame.float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            writer.write(cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _save_visual_pair(
    reference: torch.Tensor,
    prediction: torch.Tensor,
    output_dir: Path,
    *,
    save_images: bool,
    save_videos: bool,
    prefix: str,
    comparison_gap: int = 8,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    if reference.shape != prediction.shape:
        raise ValueError("Visualization sequences must have identical shapes")
    if save_images:
        _save_strip(reference, output_dir / f"{prefix}_reference.png")
        _save_strip(prediction, output_dir / f"{prefix}_prediction.png")
        if comparison_gap < 0:
            raise ValueError("comparison_gap must be non-negative")
        gap = torch.ones(
            (reference.shape[0], 3, comparison_gap, reference.shape[3]),
            dtype=reference.dtype,
        )
        comparison = torch.cat((reference, gap, prediction), dim=2)
        _save_strip(comparison, output_dir / f"{prefix}_comparison.png")
        artifacts.update(
            {
                f"{prefix}_reference_image": f"{prefix}_reference.png",
                f"{prefix}_prediction_image": f"{prefix}_prediction.png",
                f"{prefix}_comparison_image": f"{prefix}_comparison.png",
            }
        )
    if save_videos:
        _write_video(reference, output_dir / f"{prefix}_reference.mp4")
        _write_video(prediction, output_dir / f"{prefix}_prediction.mp4")
        artifacts.update(
            {
                f"{prefix}_reference_video": f"{prefix}_reference.mp4",
                f"{prefix}_prediction_video": f"{prefix}_prediction.mp4",
            }
        )
    return artifacts


def _candidate_metadata(candidate: Candidate) -> dict[str, Any]:
    result = {
        "dataset": candidate.dataset,
        "split": candidate.split,
        "folder": candidate.folder,
        "window_index": candidate.window_index,
        "sample_id": candidate.sample_id,
        "frame_indices": list(candidate.frame_indices),
    }
    if candidate.metadata:
        result["metadata"] = dict(candidate.metadata)
    return result


def _load_candidate(dataset: Any, candidate: Candidate) -> dict[str, Any]:
    sample = dataset[candidate.runtime_index]
    if sample["observations"].shape[0] != len(candidate.frame_indices):
        raise RuntimeError(
            f"Sampler returned {sample['observations'].shape[0]} frames for {candidate.sample_id}, "
            f"expected {len(candidate.frame_indices)}"
        )
    return sample


def _validated_rollout_states(
    output: Any,
    *,
    action_count: int,
    state_shape: tuple[int, ...],
) -> torch.Tensor:
    if not isinstance(output, RolloutOutput):
        raise TypeError("LAM rollout_from_context() must return RolloutOutput")
    states = output.rollout_states
    expected = (1, action_count + 1, *state_shape)
    if tuple(states.shape) != expected:
        raise ValueError(
            f"LAM rollout returned {tuple(states.shape)}, expected {expected}"
        )
    return states


def _metric_names(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    values = cfg.get("metrics", [])
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)):
        raise TypeError("quantitative.metrics must be a list")
    return tuple(str(value) for value in values)


def _state_metrics(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    per_step = state_mse_per_step(predicted, target)
    return {
        "state.mse": sum(per_step) / len(per_step),
        "state.mse_per_step": per_step,
    }


def _flatten_numeric_metrics(
    value: Any,
    prefix: str = "",
) -> list[tuple[str, list[float]]]:
    """Flatten result metrics while ignoring metric implementation metadata."""

    if isinstance(value, Mapping):
        if "per_frame" in value:
            per_frame = value["per_frame"]
            if isinstance(per_frame, Mapping) and prefix:
                # FrameMetricSuite names leaves as ``rgb.psnr`` while the
                # result already places them under ``rgb`` or ``rgb.normal``.
                per_frame = {
                    str(key)[len("rgb.") :] if str(key).startswith("rgb.") else str(key): child
                    for key, child in per_frame.items()
                }
            return _flatten_numeric_metrics(per_frame, prefix)
        flattened: list[tuple[str, list[float]]] = []
        for key, child in value.items():
            if key == "metadata":
                continue
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.extend(_flatten_numeric_metrics(child, child_prefix))
        return flattened
    if isinstance(value, (list, tuple)):
        numbers = [
            float(item)
            for item in value
            if isinstance(item, Number)
            and not isinstance(item, bool)
            and math.isfinite(float(item))
        ]
        return [(prefix, numbers)] if prefix and numbers else []
    if isinstance(value, Number) and not isinstance(value, bool):
        number = float(value)
        return [(prefix, [number])] if prefix and math.isfinite(number) else []
    return []


class _StreamingMetricGroup:
    """Accumulate the same macro metrics without retaining result records."""

    def __init__(self) -> None:
        self.sample_count = 0
        self.sample_sums: defaultdict[str, float] = defaultdict(float)
        self.sample_counts: defaultdict[str, int] = defaultdict(int)
        self.step_sums: defaultdict[str, defaultdict[int, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.step_counts: defaultdict[str, defaultdict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def add(self, result: Mapping[str, Any]) -> None:
        self.sample_count += 1
        metrics = result.get("metrics", {})
        for key, values in _flatten_numeric_metrics(metrics):
            if not values:
                continue
            self.sample_sums[key] += sum(values) / len(values)
            self.sample_counts[key] += 1
            if len(values) > 1:
                for index, value in enumerate(values):
                    self.step_sums[key][index] += value
                    self.step_counts[key][index] += 1

    def finish(self) -> dict[str, Any]:
        # Per-step metrics are represented by per_step_mean. Their scalar
        # mean is redundant with the corresponding aggregate metric (for
        # example, state.mse), so keep only scalar metrics here.
        return {
            "sample_count": self.sample_count,
            "metrics_mean": {
                key: self.sample_sums[key] / self.sample_counts[key]
                for key in sorted(self.sample_sums)
                if self.sample_counts[key] and not key.endswith("_per_step")
            },
            "per_step_mean": {
                key: [
                    self.step_sums[key][index] / self.step_counts[key][index]
                    for index in sorted(self.step_sums[key])
                    if self.step_counts[key][index]
                ]
                for key in sorted(self.step_sums)
            },
        }


class _StreamingAggregation:
    def __init__(self) -> None:
        self.overall = _StreamingMetricGroup()

    def add(self, result: Mapping[str, Any]) -> None:
        self.overall.add(result)

    def finish(self) -> dict[str, Any]:
        return {
            "method": "macro_sample",
            "overall": self.overall.finish(),
        }


def _dataset_specs(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    values = data.get("datasets")
    if not isinstance(values, list) or not values:
        raise ValueError("data.datasets must be a non-empty list")
    return [dict(_mapping(value, "data.datasets entry")) for value in values]


def _build_dataset(
    data: Mapping[str, Any],
    name: str,
    split: str,
    horizon: int,
    seed: int,
    preparation_seed: int,
) -> Any:
    from act_lam.data.build import build_dataset_runtime

    image_size = int(data.get("image_size", 256))
    return build_dataset_runtime(
        data,
        name,
        split=split,
        seq_len=int(horizon),
        image_size=image_size,
        seed=int(seed),
        preparation_seed=int(preparation_seed),
    )


def _candidate_matches(candidate: Candidate, item: Mapping[str, Any]) -> bool:
    sample_id = item.get("sample_id")
    folder = item.get("folder")
    window_index = item.get("window_index")
    return bool(
        (sample_id is not None and candidate.sample_id == str(sample_id))
        or (
            folder is not None
            and candidate.folder == str(folder)
            and (window_index is None or candidate.window_index == int(window_index))
        )
    )


def _iter_selected_candidates(
    dataset: Any,
    dataset_name: str,
    split: str,
    selection: Mapping[str, Any] | None,
    *,
    seed: int,
    max_samples: int | None = None,
):
    options = selection_config(selection)
    strategy = options["strategy"]
    unit = options["unit"]
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    if unit == "pair":
        raise ValueError("pair selection is only valid for paired evaluation tasks")

    if strategy == "all":
        source = (
            iter_folder_candidates(dataset, dataset_name, split)
            if unit == "folder"
            else iter_candidates(dataset, dataset_name, split)
        )
        emitted = 0
        for position, candidate in enumerate(source):
            if position % options["every_n"]:
                continue
            yield candidate
            emitted += 1
            if max_samples is not None and emitted >= max_samples:
                return
        if emitted == 0:
            raise ValueError(f"No evaluation windows available for {dataset_name}:{split}")
        return

    if strategy == "sampled":
        count = options["count"]
        if count is None:
            raise ValueError("sampled selection requires selection.count")
        if unit == "folder":
            pool = list(iter_folder_candidates(dataset, dataset_name, split))
            if count > len(pool):
                raise ValueError(f"Requested {count} samples but only {len(pool)} are available")
            selected = random.Random(int(seed)).sample(pool, count)
        else:
            if count > len(dataset):
                raise ValueError(f"Requested {count} samples but only {len(dataset)} are available")
            selected_indices = random.Random(int(seed)).sample(range(len(dataset)), count)
            selected_index_set = set(selected_indices)
            selected_by_index = {
                candidate.runtime_index: candidate
                for candidate in iter_candidates(dataset, dataset_name, split)
                if candidate.runtime_index in selected_index_set
            }
            selected = [selected_by_index[index] for index in selected_indices]
        if max_samples is not None:
            selected = selected[:max_samples]
        yield from selected
        return

    items = options["items"]
    if not items:
        raise ValueError("explicit selection requires non-empty selection.items")
    matches: list[Candidate | None] = [None] * len(items)
    for candidate in iter_candidates(dataset, dataset_name, split):
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise TypeError("explicit selection items must be mappings")
            if matches[index] is None and _candidate_matches(candidate, item):
                matches[index] = candidate
    missing = [dict(item) for item, match in zip(items, matches) if match is None]
    if missing:
        raise ValueError(f"Explicit evaluation items were not found: {missing}")
    selected = [match for match in matches if match is not None]
    if max_samples is not None:
        selected = selected[:max_samples]
    yield from selected


def _find_candidate(
    dataset: Any,
    dataset_name: str,
    split: str,
    item: Mapping[str, Any],
) -> Candidate:
    for candidate in iter_candidates(dataset, dataset_name, split):
        if _candidate_matches(candidate, item):
            return candidate
    raise ValueError(f"Evaluation item was not found: {dict(item)}")


def _pair_candidate_key(candidate: Candidate) -> tuple[Any, ...]:
    return (candidate.dataset, candidate.split, candidate.folder, candidate.frame_indices)


def _pair_value_key(value: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(value.get("dataset")),
        str(value.get("split", "validation")),
        str(value.get("folder")),
        tuple(int(item) for item in value.get("frame_indices", ())),
    )


def _resolve_pair(
    pair: Mapping[str, Any],
    datasets: Mapping[tuple[str, str], Any],
    cache: dict[tuple[Any, ...], Candidate],
) -> tuple[Candidate, Candidate]:
    resolved: list[Candidate] = []
    for side in ("source", "target"):
        value = _mapping(pair.get(side), f"pair.{side}")
        key = _pair_value_key(value)
        candidate = cache.get(key)
        if candidate is None:
            dataset_key = (str(value.get("dataset")), str(value.get("split", "validation")))
            dataset = datasets.get(dataset_key)
            if dataset is None:
                raise ValueError(f"Pair dataset is not configured: {dataset_key}")
            candidate = _find_candidate(dataset, dataset_key[0], dataset_key[1], value)
            cache[key] = candidate
        resolved.append(candidate)
    return resolved[0], resolved[1]


@torch.inference_mode()
def _run_self_rollout(
    *,
    dataset: Any,
    candidate: Candidate,
    runtime: Any,
    device: torch.device,
    metric_suite: FrameMetricSuite | None,
    output_root: Path,
    visualization: Mapping[str, Any],
    encode_chunk_size: int,
    decode_chunk_size: int,
) -> dict[str, Any]:
    sample = _load_candidate(dataset, candidate)
    observations = sample["observations"].float()
    states = encode_states(runtime.representation, observations, device, encode_chunk_size)
    model_states = states.unsqueeze(0).to(device, non_blocking=True)
    latent_actions = runtime.model.get_latent_actions(model_states)
    rollout_output = runtime.model.rollout_from_context(model_states[:, 0], latent_actions)
    rollout_states = _validated_rollout_states(
        rollout_output,
        action_count=states.shape[0] - 1,
        state_shape=tuple(states.shape[1:]),
    ).squeeze(0).float().cpu()
    result: dict[str, Any] = {
        "task": "self_rollout",
        "sample": _candidate_metadata(candidate),
        "horizon": int(observations.shape[0]),
        "latent_source": "full_source_clip",
        "metrics": _state_metrics(rollout_states, states),
        "artifacts": {},
        "representation": runtime.representation.metadata(),
    }
    output_dir = output_root / _safe_slug(candidate.sample_id)
    if visualization.get("enabled", False):
        if not runtime.representation.rgb_visualization_available:
            result["unavailable"] = {"rgb": "decoder_not_configured"}
        else:
            predicted = decode_states(runtime.representation, rollout_states, device, decode_chunk_size)
            reference = observations
            result["artifacts"].update(
                _save_visual_pair(
                    reference,
                    predicted,
                    output_dir,
                    save_images=bool(visualization.get("save_images", True)),
                    save_videos=bool(visualization.get("save_videos", False)),
                    prefix="rollout",
                )
            )
    if metric_suite is not None:
        if not runtime.representation.rgb_visualization_available:
            result["unavailable"] = {"rgb": "decoder_not_configured"}
        else:
            predicted = decode_states(runtime.representation, rollout_states[1:], device, decode_chunk_size)
            result["metrics"]["rgb"] = metric_suite.compare(predicted, observations[1:])
    return result


@torch.inference_mode()
def _run_transfer(
    *,
    source_dataset: Any,
    target_dataset: Any,
    source: Candidate,
    target: Candidate,
    runtime: Any,
    device: torch.device,
    metric_suite: FrameMetricSuite | None,
    output_root: Path,
    visualization: Mapping[str, Any],
    encode_chunk_size: int,
    decode_chunk_size: int,
) -> dict[str, Any]:
    source_sample = _load_candidate(source_dataset, source)
    target_sample = _load_candidate(target_dataset, target)
    source_observations = source_sample["observations"].float()
    target_initial = target_sample["observations"][0:1].float()
    source_states = encode_states(runtime.representation, source_observations, device, encode_chunk_size)
    target_states = encode_states(runtime.representation, target_initial, device, encode_chunk_size)
    source_latent = runtime.model.get_latent_actions(source_states.unsqueeze(0).to(device))
    target_output = runtime.model.rollout_from_context(
        target_states[0].unsqueeze(0).to(device), source_latent
    )
    target_states_generated = _validated_rollout_states(
        target_output,
        action_count=source_observations.shape[0] - 1,
        state_shape=tuple(target_states.shape[1:]),
    ).squeeze(0).float().cpu()
    result: dict[str, Any] = {
        "task": "action_transfer",
        "source": _candidate_metadata(source),
        "target": _candidate_metadata(target),
        "horizon": int(source_observations.shape[0]),
        "latent_source": "full_source_clip",
        "metrics": {},
        "artifacts": {},
        "representation": runtime.representation.metadata(),
        "target_future_used_by_model": False,
    }
    output_dir = output_root / _safe_slug(f"{source.sample_id}__to__{target.sample_id}")
    if visualization.get("enabled", False):
        if not runtime.representation.rgb_visualization_available:
            result["unavailable"] = {"rgb": "decoder_not_configured"}
        else:
            generated = decode_states(runtime.representation, target_states_generated, device, decode_chunk_size)
            result["artifacts"].update(
                _save_visual_pair(
                    target_sample["observations"].float(),
                    generated,
                    output_dir,
                    save_images=bool(visualization.get("save_images", True)),
                    save_videos=bool(visualization.get("save_videos", False)),
                    prefix="transfer_target",
                )
            )
    return result


def run_evaluation(cfg: DictConfig | Mapping[str, Any], checkpoint: str | Path | None = None) -> Path:
    """Run one configured evaluation and return its output directory."""

    config = OmegaConf.to_container(cfg, resolve=True) if not isinstance(cfg, dict) else cfg
    if not isinstance(config, dict):
        raise TypeError("Evaluation config must resolve to a mapping")
    evaluation = _mapping(config.get("evaluation", {}), "evaluation")
    mode = str(evaluation.get("mode", "quantitative"))
    task = str(evaluation.get("task", "self_rollout"))
    if mode not in {"qualitative", "quantitative"}:
        raise ValueError("evaluation.mode must be qualitative or quantitative")
    if task not in {"self_rollout", "action_transfer"}:
        raise ValueError("Unsupported evaluation.task")
    if mode == "quantitative" and task == "action_transfer":
        raise ValueError("action_transfer is qualitative-only")
    checkpoint_value = checkpoint or _mapping(config.get("model", {}), "model").get("checkpoint")
    if not checkpoint_value:
        raise ValueError("model.checkpoint is required")
    checkpoint_path = resolve_checkpoint(checkpoint_value)
    horizon = int(evaluation.get("horizon", 16))
    if horizon < 2:
        raise ValueError("evaluation.horizon must be at least 2")
    seed = int(evaluation.get("seed", config.get("seed", 42)))
    data = _mapping(config.get("data"), "data")
    qualitative = _mapping(config.get("qualitative", {}), "qualitative")
    visualization = _mapping(qualitative.get("visualization", {}), "qualitative.visualization")
    visual_enabled = mode == "qualitative" and bool(visualization.get("enabled", False))
    metric_names = _metric_names(_mapping(config.get("quantitative", {}), "quantitative")) if mode == "quantitative" else ()
    dataset_specs = _dataset_specs(data)
    if len(dataset_specs) != 1:
        names = [str(spec.get("name", "<unnamed>")) for spec in dataset_specs]
        raise ValueError(
            "Evaluation requires exactly one dataset; got "
            f"{len(dataset_specs)} ({', '.join(names)}). "
            "Select one with data=<dataset_name>."
        )
    need_decoder = visual_enabled or any(name.startswith("rgb.") for name in metric_names)
    requested_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = str(evaluation.get("precision", "fp32"))
    accelerator = create_accelerator(requested_device, precision)
    device = accelerator.device
    required = ["get_latent_actions", "rollout_from_context"]
    runtime = load_runtime(checkpoint_path, "", device, need_decoder=need_decoder, required_methods=required)
    output_root, run_metadata = resolve_evaluation_output(
        config,
        evaluation,
        runtime.payload,
        checkpoint_path,
        task=task,
        mode=mode,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    metric_suite = (
        FrameMetricSuite(device, metric_names)
        if mode == "quantitative" and any(name.startswith("rgb.") for name in metric_names)
        else None
    )
    datasets: dict[tuple[str, str], Any] = {}
    for spec in dataset_specs:
        name = str(spec["name"])
        split = str(spec.get("split", "validation"))
        dataset = _build_dataset(
            data,
            name,
            split,
            horizon,
            seed,
            preparation_seed=int(config.get("seed", 42)),
        )
        datasets[(name, split)] = dataset
    aggregation_state = _StreamingAggregation()
    result_count = 0
    pair_cache: dict[tuple[Any, ...], Candidate] = {}

    with (output_root / "results.jsonl").open("w", encoding="utf-8") as results_handle:
        def record_result(result: dict[str, Any]) -> None:
            nonlocal result_count
            result.update(
                {
                    "run_name": run_metadata["run_name"],
                    "model": run_metadata["model"],
                    "checkpoint": str(checkpoint_path),
                }
            )
            results_handle.write(json.dumps(result, sort_keys=True) + "\n")
            results_handle.flush()
            aggregation_state.add(result)
            result_count += 1

        with accelerator.autocast():
            if task == "self_rollout":
                selection = qualitative.get("selection", {}) if mode == "qualitative" else {"strategy": "all", "unit": "window"}
                max_samples = _mapping(config.get("quantitative", {}), "quantitative").get("max_samples") if mode == "quantitative" else None
                for key, dataset in datasets.items():
                    selected = _iter_selected_candidates(
                        dataset,
                        key[0],
                        key[1],
                        selection,
                        seed=seed,
                        max_samples=None if max_samples is None else int(max_samples),
                    )
                    for candidate in selected:
                        record_result(
                            _run_self_rollout(
                                dataset=dataset,
                                candidate=candidate,
                                runtime=runtime,
                                device=device,
                                metric_suite=metric_suite,
                                output_root=output_root,
                                visualization=visualization if mode == "qualitative" else {"enabled": False},
                                encode_chunk_size=16,
                                decode_chunk_size=4,
                            )
                        )
            else:
                pair_values = _mapping(config.get("transfer", {}), "transfer")
                manifest_path = pair_values.get("pair_manifest")
                global_selection = qualitative.get("selection", {}) if mode == "qualitative" else {}
                global_options = dict(global_selection) if isinstance(global_selection, Mapping) else {}
                if manifest_path:
                    pair_values_iter = iter_pair_manifest(manifest_path)
                else:
                    explicit_items = global_options.get("items", [])
                    if mode == "qualitative" and global_options.get("strategy") == "explicit" and explicit_items:
                        def explicit_pair_values():
                            for index, item in enumerate(explicit_items):
                                item_map = _mapping(item, "selection.items entry")
                                source_value = _mapping(item_map.get("source"), "pair.source")
                                target_value = _mapping(item_map.get("target"), "pair.target")
                                source_key = (str(source_value["dataset"]), str(source_value.get("split", "validation")))
                                target_key = (str(target_value["dataset"]), str(target_value.get("split", "validation")))
                                source = _find_candidate(datasets[source_key], source_key[0], source_key[1], source_value)
                                target = _find_candidate(datasets[target_key], target_key[0], target_key[1], target_value)
                                pair_cache[_pair_candidate_key(source)] = source
                                pair_cache[_pair_candidate_key(target)] = target
                                yield {
                                    "pair_id": str(item_map.get("pair_id", f"pair_{index:06d}")),
                                    "source": source.as_dict(),
                                    "target": target.as_dict(),
                                    "horizon": horizon,
                                    "seed": seed,
                                }
                        pair_values_iter = explicit_pair_values()
                    else:
                        source_cfg = _mapping(pair_values.get("source"), "transfer.source")
                        target_cfg = _mapping(pair_values.get("target"), "transfer.target")
                        source_key = (str(source_cfg["dataset"]), str(source_cfg.get("split", "validation")))
                        target_key = (str(target_cfg["dataset"]), str(target_cfg.get("split", "validation")))
                        if mode == "qualitative" and global_options.get("strategy") in {"sampled", "all"}:
                            src_selection = {
                                "strategy": global_options["strategy"],
                                "unit": "folder",
                                "count": global_options.get("count"),
                                "every_n": global_options.get("every_n", 1),
                            }
                            tgt_selection = dict(src_selection)
                        else:
                            src_selection = source_cfg.get("selection", {"strategy": "sampled", "unit": "folder", "count": 1})
                            tgt_selection = target_cfg.get("selection", {"strategy": "sampled", "unit": "folder", "count": 1})
                        source_pool = list(_iter_selected_candidates(datasets[source_key], source_key[0], source_key[1], src_selection, seed=seed))
                        target_pool = list(_iter_selected_candidates(datasets[target_key], target_key[0], target_key[1], tgt_selection, seed=seed + 1))
                        pair_cache.update({_pair_candidate_key(candidate): candidate for candidate in source_pool + target_pool})
                        pair_count = global_options.get("count") if global_options.get("strategy") == "sampled" else None
                        pair_values_iter = iter_pairs(source_pool, target_pool, count=pair_count, horizon=horizon, seed=seed)
                        if global_options.get("strategy") == "all":
                            every_n = int(global_options.get("every_n", 1))
                            pair_values_iter = (pair for index, pair in enumerate(pair_values_iter) if index % every_n == 0)
                with (output_root / "pairs.jsonl").open("w", encoding="utf-8") as pairs_handle:
                    for pair in pair_values_iter:
                        pairs_handle.write(json.dumps(dict(pair), sort_keys=True) + "\n")
                        pairs_handle.flush()
                        source, target = _resolve_pair(pair, datasets, pair_cache)
                        source_key = (source.dataset, source.split)
                        target_key = (target.dataset, target.split)
                        record_result(
                            _run_transfer(
                                source_dataset=datasets[source_key],
                                target_dataset=datasets[target_key],
                                source=source,
                                target=target,
                                runtime=runtime,
                                device=device,
                                metric_suite=metric_suite,
                                output_root=output_root,
                                visualization=visualization if mode == "qualitative" else {"enabled": False},
                                encode_chunk_size=16,
                                decode_chunk_size=4,
                            )
                        )
    aggregation = aggregation_state.finish()
    _write_json(
        output_root / "summary.json",
        {
            "run_name": run_metadata["run_name"],
            "auto_named": run_metadata["auto_named"],
            "mode": mode,
            "task": task,
            "checkpoint": str(checkpoint_path),
            "model": run_metadata["model"],
            "source_lam": run_metadata["source_lam"],
            "output_dir": str(output_root),
            "sample_count": result_count,
            "metrics_aggregated": bool(aggregation["overall"]["metrics_mean"]),
            "aggregation": aggregation,
            "representation": runtime.representation.metadata(),
            "precision": precision,
            "device": str(device),
        },
    )
    return output_root


__all__ = ["resolve_evaluation_output", "run_evaluation"]
