"""Latent-action UMAP evaluation without changing the main evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch
from omegaconf import DictConfig, OmegaConf

from .common import create_accelerator, encode_states, load_runtime, resolve_checkpoint
from .runner import (
    _build_dataset,
    _iter_selected_candidates,
    _load_candidate,
    _mapping,
    _write_json,
    resolve_evaluation_output,
)


def _as_config_dict(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    value = OmegaConf.to_container(cfg, resolve=True) if not isinstance(cfg, dict) else cfg
    if not isinstance(value, dict):
        raise TypeError("Evaluation config must resolve to a mapping")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _source_specs(data: Mapping[str, Any], sources: Any) -> list[dict[str, str]]:
    if not isinstance(sources, list) or not sources:
        raise ValueError("latent_umap.sources must be a non-empty list")
    available = {
        str(spec["name"]): spec
        for spec in data.get("datasets", [])
        if isinstance(spec, Mapping) and "name" in spec
    }
    result: list[dict[str, str]] = []
    for source in sources:
        if not isinstance(source, Mapping) or "dataset" not in source:
            raise TypeError("Each latent_umap source needs a dataset")
        name = str(source["dataset"])
        if name not in available:
            raise ValueError(f"UMAP source dataset is not configured in data.datasets: {name}")
        result.append({"dataset": name, "split": str(source.get("split", "validation"))})
    return result


def _write_points(path: Path, points: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for point in points:
            handle.write(json.dumps(_jsonable(point), sort_keys=True) + "\n")


def export_latent_umap(
    cfg: DictConfig | Mapping[str, Any],
    checkpoint: str | Path | None = None,
) -> Path:
    """Extract transition-level latent actions and save a UMAP projection."""

    config = _as_config_dict(cfg)
    options = _mapping(config.get("latent_umap", {}), "latent_umap")
    if not bool(options.get("enabled", True)):
        raise ValueError("Set latent_umap.enabled=true to run latent UMAP")

    checkpoint_value = checkpoint or _mapping(config.get("model", {}), "model").get("checkpoint")
    if not checkpoint_value:
        raise ValueError("model.checkpoint is required")
    checkpoint_path = resolve_checkpoint(checkpoint_value)
    data = _mapping(config.get("data"), "data")
    evaluation = _mapping(config.get("evaluation", {}), "evaluation")
    seed = int(options.get("seed", config.get("seed", 42)))
    horizon = int(evaluation.get("horizon", 16))
    if horizon < 2:
        raise ValueError("evaluation.horizon must be at least 2")

    requested_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accelerator = create_accelerator(requested_device, str(evaluation.get("precision", "fp32")))
    device = accelerator.device
    runtime = load_runtime(
        checkpoint_path,
        "",
        device,
        need_decoder=False,
        required_methods=("get_latent_actions",),
    )
    output_root, run_metadata = resolve_evaluation_output(
        config,
        evaluation,
        runtime.payload,
        checkpoint_path,
        task="latent_umap",
        mode="qualitative",
    )
    output_root.mkdir(parents=True, exist_ok=True)

    selection = _mapping(options.get("selection", {}), "latent_umap.selection")
    max_windows = options.get("max_windows")
    max_points = options.get("max_points")
    max_windows = None if max_windows is None else int(max_windows)
    max_points = None if max_points is None else int(max_points)
    if max_windows is not None and max_windows <= 0:
        raise ValueError("latent_umap.max_windows must be positive")
    if max_points is not None and max_points <= 0:
        raise ValueError("latent_umap.max_points must be positive")

    latent_chunks: list[torch.Tensor] = []
    point_metadata: list[dict[str, Any]] = []
    window_count = 0
    point_count = 0
    sources = _source_specs(data, options.get("sources"))
    with torch.inference_mode(), accelerator.autocast():
        for source_index, source in enumerate(sources):
            if max_windows is not None and window_count >= max_windows:
                break
            dataset_name = source["dataset"]
            split = source["split"]
            dataset = _build_dataset(data, dataset_name, split, horizon, seed + source_index)
            remaining_windows = None if max_windows is None else max_windows - window_count
            candidates = _iter_selected_candidates(
                dataset,
                dataset_name,
                split,
                selection,
                seed=seed + source_index,
                max_samples=remaining_windows,
            )
            for candidate in candidates:
                if max_points is not None and point_count >= max_points:
                    break
                sample = _load_candidate(dataset, candidate)
                observations = sample["observations"]
                states = encode_states(runtime.representation, observations, device, chunk_size=16)
                latent = runtime.model.get_latent_actions(states.unsqueeze(0).to(device))
                if not isinstance(latent, torch.Tensor) or latent.ndim != 3:
                    raise ValueError(
                        "get_latent_actions() must return [B,T-1,D], "
                        f"got {type(latent).__name__} with shape {getattr(latent, 'shape', None)}"
                    )
                latent = latent[0].detach().float().cpu()
                expected_transitions = max(0, len(candidate.frame_indices) - 1)
                if latent.shape[0] != expected_transitions:
                    raise ValueError(
                        f"Latent action count {latent.shape[0]} does not match "
                        f"window transitions {expected_transitions} for {candidate.sample_id}"
                    )
                keep = latent.shape[0]
                if max_points is not None:
                    keep = min(keep, max_points - point_count)
                if keep:
                    latent_chunks.append(latent[:keep])
                    for transition_index in range(keep):
                        point_metadata.append(
                            {
                                "dataset": candidate.dataset,
                                "split": candidate.split,
                                "folder": candidate.folder,
                                "window_index": candidate.window_index,
                                "sample_id": candidate.sample_id,
                                "transition_index": transition_index,
                                "source_frame_index": candidate.frame_indices[transition_index],
                                "target_frame_index": candidate.frame_indices[transition_index + 1],
                                "frame_indices": list(candidate.frame_indices),
                            }
                        )
                    point_count += keep
                window_count += 1
                del states, latent, observations, sample
            del dataset

    if not latent_chunks:
        raise ValueError("UMAP selection produced no latent-action transitions")
    latents = torch.cat(latent_chunks, dim=0).numpy()
    if latents.shape[0] < 3:
        raise ValueError("UMAP requires at least three latent-action points")

    standardize = bool(options.get("standardize", True))
    if standardize:
        mean = latents.mean(axis=0, keepdims=True)
        std = latents.std(axis=0, keepdims=True)
        latents = (latents - mean) / (std + 1e-6)

    try:
        import matplotlib.pyplot as plt
        import numpy as np
        import umap
    except ImportError as exc:
        raise RuntimeError(
            "Latent UMAP requires optional dependencies: "
            "pip install umap-learn matplotlib"
        ) from exc

    requested_neighbors = int(options.get("n_neighbors", 15))
    if requested_neighbors < 2:
        raise ValueError("latent_umap.n_neighbors must be at least 2")
    effective_neighbors = min(requested_neighbors, latents.shape[0] - 1)
    reducer = umap.UMAP(
        n_neighbors=effective_neighbors,
        min_dist=float(options.get("min_dist", 0.5)),
        metric=str(options.get("metric", "euclidean")),
        random_state=seed,
    )
    embedding = np.asarray(reducer.fit_transform(latents), dtype="float32")
    np.save(output_root / "embedding.npy", embedding)
    if bool(options.get("save_latents", False)):
        np.save(output_root / "latent_actions.npy", latents.astype("float32"))

    for index, metadata in enumerate(point_metadata):
        metadata["point_index"] = index
        metadata["x"] = float(embedding[index, 0])
        metadata["y"] = float(embedding[index, 1])
    _write_points(output_root / "points.jsonl", point_metadata)

    color_by = str(options.get("color_by", "transition_index"))
    values = [metadata.get(color_by, "unknown") for metadata in point_metadata]
    if color_by == "transition_index":
        colors = np.asarray(values, dtype="float32")
    else:
        labels = {value: index for index, value in enumerate(sorted({str(v) for v in values}))}
        colors = np.asarray([labels[str(value)] for value in values], dtype="float32")
    plt.figure(figsize=(8, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=colors, s=8, alpha=0.8)
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.title("Latent action UMAP")
    plt.tight_layout()
    plt.savefig(output_root / "plot.png", dpi=180)
    plt.close()

    _write_json(
        output_root / "config.json",
        {"latent_umap": _jsonable(options), "sources": _jsonable(sources)},
    )
    _write_json(
        output_root / "summary.json",
        {
            "run_name": run_metadata["run_name"],
            "model": run_metadata["model"],
            "source_lam": run_metadata["source_lam"],
            "checkpoint": str(checkpoint_path),
            "output_dir": str(output_root),
            "representation": runtime.representation.metadata(),
            "sources": sources,
            "window_count": window_count,
            "point_count": int(latents.shape[0]),
            "standardized": standardize,
            "n_neighbors_requested": requested_neighbors,
            "n_neighbors_effective": effective_neighbors,
            "min_dist": float(options.get("min_dist", 0.5)),
            "metric": str(options.get("metric", "euclidean")),
            "seed": seed,
        },
    )
    return output_root


__all__ = ["export_latent_umap"]
