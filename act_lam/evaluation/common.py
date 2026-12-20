"""Shared runtime and representation helpers for evaluation workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from omegaconf import DictConfig, OmegaConf

from act_lam.models.lam import build_lam
from act_lam.models.representation import VisualRepresentation, build_representation
from act_lam.utils.experiment_paths import resolve_checkpoint


def create_accelerator(device: torch.device, precision: str = "fp32") -> Any:
    """Create the inference runtime without changing evaluator call signatures."""

    # Accelerate imports a large optional dependency graph on some shared
    # filesystems. Keep CLI import/help paths lightweight and load it only when
    # an evaluation actually starts.
    from accelerate import Accelerator

    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be one of: fp32, bf16, fp16")
    if device.type == "cpu" and precision == "fp16":
        raise ValueError("fp16 inference requires CUDA")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    return Accelerator(
        mixed_precision="no" if precision == "fp32" else precision,
        cpu=device.type == "cpu",
    )


@dataclass(frozen=True)
class EvaluationRuntime:
    payload: dict[str, Any]
    config: DictConfig
    representation: VisualRepresentation
    model: torch.nn.Module


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = ("model", "representation", "model_state", "config")
    if not isinstance(payload, dict) or any(field not in payload for field in required):
        raise ValueError(f"Checkpoint is missing required ACT-LAM fields: {path}")
    return payload


def config_from_checkpoint(payload: dict[str, Any], config_path: str | Path) -> DictConfig:
    del config_path
    saved_config = payload.get("config")
    if not isinstance(saved_config, dict):
        raise ValueError("Checkpoint is missing the resolved training config")
    return OmegaConf.create(saved_config)


def load_runtime(
    checkpoint_path: Path,
    config_path: str | Path,
    device: torch.device,
    *,
    need_decoder: bool,
    required_methods: Iterable[str] = (),
) -> EvaluationRuntime:
    payload = load_checkpoint(checkpoint_path)
    config = config_from_checkpoint(payload, config_path)
    representation = build_representation(config, device, rank=0, need_decoder=need_decoder)
    model = build_lam(config.model, representation, device).eval()
    model.load_state_dict(payload["model_state"])
    missing_methods = [
        name for name in required_methods if not callable(getattr(model, name, None))
    ]
    if missing_methods:
        raise TypeError(
            f"LAM model {type(model).__name__} is missing evaluation methods: "
            f"{', '.join(missing_methods)}"
        )
    return EvaluationRuntime(payload, config, representation, model)


@torch.inference_mode()
def encode_states(
    representation: VisualRepresentation,
    observations: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    if observations.ndim != 4 or observations.shape[1] != 3:
        raise ValueError(f"Expected observations [T,3,H,W], got {tuple(observations.shape)}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks = []
    for chunk in observations.split(chunk_size):
        states = representation.encode_video(chunk.unsqueeze(0).to(device, non_blocking=True))
        chunks.append(states.squeeze(0).float().cpu())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def decode_states(
    representation: VisualRepresentation,
    states: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    if not representation.rgb_visualization_available:
        raise RuntimeError("RGB visualization is unavailable for this representation")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    images = []
    for chunk in states.split(chunk_size):
        images.append(
            representation.decode_video(chunk.to(device, non_blocking=True))
            .float()
            .cpu()
        )
    return torch.cat(images, dim=0).clamp(0.0, 1.0)
