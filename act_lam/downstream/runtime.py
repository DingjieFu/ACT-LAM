"""Downstream-only model loading, freezing and latent-action extraction."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from act_lam.evaluation.common import load_runtime, resolve_checkpoint
from act_lam.models.interface import capabilities
from act_lam.utils.experiment_paths import resolve_lam_run


@dataclass
class DownstreamRuntime:
    checkpoint: Path
    representation: torch.nn.Module
    model: torch.nn.Module
    payload: dict[str, Any]
    device: torch.device
    precision: str

    @property
    def metadata(self) -> dict[str, Any]:
        model_meta = self.payload.get("model", {})
        representation_meta = self.payload.get("representation", {})
        source = resolve_lam_run(self.checkpoint)
        return {
            "checkpoint": str(self.checkpoint),
            "training_run": source.training_run,
            "source_lam": source.as_dict(),
            "model": model_meta,
            "representation": representation_meta,
            "capabilities": capabilities(self.model),
            "precision": self.precision,
        }

    def autocast(self):
        """Return the configured inference/training autocast context."""

        if self.precision == "fp32":
            return nullcontext()
        if self.device.type == "cpu" and self.precision == "fp16":
            raise ValueError("runtime.precision=fp16 requires CUDA")
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError(
                f"precision={self.precision!r} is unsupported on {self.device.type}"
            )
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast(device_type=self.device.type, dtype=dtype)


def make_grad_scaler(runtime: DownstreamRuntime):
    """Create a scaler only for CUDA fp16, where it is required for stability."""

    if runtime.precision != "fp16" or runtime.device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):  # PyTorch < 2.0 compatibility.
        return torch.cuda.amp.GradScaler(enabled=True)


def load_downstream_runtime(
    checkpoint: str | Path,
    *,
    device: torch.device | None = None,
    precision: str = "fp32",
    need_decoder: bool = False,
    required_methods: tuple[str, ...] = (),
    freeze_model: bool = True,
) -> DownstreamRuntime:
    """Load an existing ACT-LAM checkpoint without changing its public contract."""

    precision = str(precision).lower()
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("runtime.precision must be one of: fp32, bf16, fp16")
    checkpoint_path = resolve_checkpoint(checkpoint)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and precision == "fp16":
        raise ValueError("runtime.precision=fp16 requires CUDA")
    loaded = load_runtime(
        checkpoint_path,
        "",
        device,
        need_decoder=need_decoder,
        required_methods=required_methods,
    )
    loaded.representation.eval()
    loaded.model.eval()
    if hasattr(loaded.representation, "requires_grad_"):
        loaded.representation.requires_grad_(False)
    if freeze_model and hasattr(loaded.model, "requires_grad_"):
        loaded.model.requires_grad_(False)
    return DownstreamRuntime(
        checkpoint=checkpoint_path,
        representation=loaded.representation,
        model=loaded.model,
        payload=loaded.payload,
        device=device,
        precision=precision,
    )


@torch.inference_mode()
def encode_observations(runtime: DownstreamRuntime, observations: torch.Tensor) -> torch.Tensor:
    if observations.ndim != 4 or observations.shape[1] != 3:
        raise ValueError(f"Expected observations [T,3,H,W], got {tuple(observations.shape)}")
    with runtime.autocast():
        states = runtime.representation.encode_video(
            observations.unsqueeze(0).to(runtime.device, non_blocking=True)
        )
    if states.ndim != 5 or states.shape[0] != 1 or states.shape[1] != observations.shape[0]:
        raise ValueError(f"Representation returned invalid states: {tuple(states.shape)}")
    return states.squeeze(0).float().cpu()


@torch.inference_mode()
def extract_latent_actions(
    runtime: DownstreamRuntime,
    observations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return encoded states and posterior latent actions for one trajectory/window."""

    states = encode_observations(runtime, observations)
    with runtime.autocast():
        latent = runtime.model.get_latent_actions(
            states.unsqueeze(0).to(runtime.device)
        )
    if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[1] != states.shape[0] - 1:
        raise ValueError(f"LAM returned invalid latent actions: {tuple(latent.shape)}")
    return states, latent.squeeze(0).float().cpu()


def extract_latent_actions_batch(
    runtime: DownstreamRuntime, observations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of windows, keeping only the current batch on device."""

    if observations.ndim != 5 or observations.shape[2] != 3:
        raise ValueError(
            f"Expected observations [B,T,3,H,W], got {tuple(observations.shape)}"
        )
    with torch.inference_mode():
        with runtime.autocast():
            states = runtime.representation.encode_video(
                observations.to(runtime.device, non_blocking=True)
            )
            latent = runtime.model.get_latent_actions(states)
    if latent.ndim != 3 or latent.shape[0] != observations.shape[0]:
        raise ValueError(f"LAM returned invalid latent actions: {tuple(latent.shape)}")
    if latent.shape[1] != observations.shape[1] - 1:
        raise ValueError(
            f"LAM returned {latent.shape[1]} transitions for {observations.shape[1]} frames"
        )
    # Clone after leaving inference mode. This creates ordinary tensors for
    # downstream autograd while avoiding a second clone in feature_extractor.
    return states.float().clone(), latent.float().clone()


def cache_fingerprint(metadata: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(metadata), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def save_cache(path: str | Path, *, metadata: Mapping[str, Any], features: torch.Tensor, actions: torch.Tensor, groups: list[str]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {**dict(metadata), "fingerprint": cache_fingerprint(metadata)},
        "features": features.float().cpu(),
        "actions": actions.float().cpu(),
        "groups": list(groups),
    }
    torch.save(payload, destination)


def load_cache(path: str | Path, *, metadata: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, list[str]] | None:
    source = Path(path)
    if not source.is_file():
        return None
    payload = torch.load(source, map_location="cpu", weights_only=False)
    stored = payload.get("metadata", {})
    if stored.get("fingerprint") != cache_fingerprint(metadata):
        raise ValueError(f"Latent cache metadata does not match: {source}")
    features = payload.get("features")
    actions = payload.get("actions")
    groups = payload.get("groups")
    if not isinstance(features, torch.Tensor) or not isinstance(actions, torch.Tensor) or not isinstance(groups, list):
        raise ValueError(f"Invalid latent cache payload: {source}")
    return features.float(), actions.float(), [str(group) for group in groups]


__all__ = [
    "DownstreamRuntime",
    "cache_fingerprint",
    "encode_observations",
    "extract_latent_actions",
    "extract_latent_actions_batch",
    "load_cache",
    "load_downstream_runtime",
    "make_grad_scaler",
    "save_cache",
]
