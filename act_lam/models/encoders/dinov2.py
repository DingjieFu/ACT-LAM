"""DiLA-compatible frozen DINOv2/RAE feature encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoImageProcessor, Dinov2WithRegistersModel

from ...utils.paths import model_root


RAE_STATS_REPO = "nyu-visionx/RAE-collections"
RAE_STATS_FILE = "stats/dinov2/wReg_base/imagenet1k/stat.pt"


def reshape_latent_stat(value: Any, channels: int) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.ndim == 1:
        if tensor.numel() != channels:
            raise ValueError(
                f"RAE statistic has {tensor.numel()} channels, expected {channels}"
            )
        return tensor.reshape(1, channels, 1, 1)
    if tensor.ndim == 3 and tensor.shape[0] == channels:
        return tensor.unsqueeze(0)
    if tensor.ndim == 4 and tensor.shape[1] == channels:
        return tensor
    raise ValueError(
        f"Unsupported RAE statistic shape {tuple(tensor.shape)} for {channels} channels"
    )


def prepare_latent_statistics(
    statistics: dict[str, Any], channels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    variance_value = statistics.get("var")
    variance = (
        torch.ones(1, channels, 1, 1)
        if variance_value is None
        else reshape_latent_stat(variance_value, channels)
    )
    mean_value = statistics.get("mean")
    mean = (
        torch.zeros_like(variance)
        if mean_value is None
        else reshape_latent_stat(mean_value, channels)
    )
    return mean, variance


class Dinov2withNorm(nn.Module):
    """DiLA's frozen DINOv2-with-registers patch-token encoder."""

    def __init__(
        self,
        dinov2_path: str,
        normalize: bool = True,
        model_cache_dir: str | Path | None = None,
        revision: str | None = None,
        allow_asset_download: bool = True,
    ) -> None:
        super().__init__()
        load_kwargs = {
            "revision": revision,
            **({"cache_dir": str(model_cache_dir)} if model_cache_dir else {}),
        }
        try:
            self.encoder = Dinov2WithRegistersModel.from_pretrained(
                dinov2_path,
                local_files_only=True,
                **load_kwargs,
            )
        except (OSError, ValueError, AttributeError):
            if not allow_asset_download:
                raise
            self.encoder = Dinov2WithRegistersModel.from_pretrained(
                dinov2_path,
                local_files_only=False,
                **load_kwargs,
            )
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        if normalize:
            self.encoder.layernorm.elementwise_affine = False
            self.encoder.layernorm.weight = None
            self.encoder.layernorm.bias = None
        self.patch_size = self.encoder.config.patch_size
        self.hidden_size = self.encoder.config.hidden_size

    def dinov2_forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(x, output_hidden_states=True)
        unused_token_num = 5  # 1 CLS token + 4 register tokens.
        return outputs.last_hidden_state[:, unused_token_num:]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dinov2_forward(x)

    def train(self, mode: bool = True):
        super().train(False)
        self.encoder.eval()
        return self


@dataclass(frozen=True)
class RAEEncoderConfig:
    """ACT-LAM configuration for DiLA's RAE encoder path."""

    encoder_config_path: str = "facebook/dinov2-with-registers-base"
    encoder_input_size: int = 224
    encoder_params: dict[str, Any] | None = None
    model_cache_dir: Path = field(
        default_factory=lambda: model_root() / "huggingface"
    )
    normalization_stat_path: Path = field(
        default_factory=lambda: model_root()
        / "rae"
        / "stats"
        / "dinov2"
        / "wReg_base"
        / "imagenet1k"
        / "stat.pt"
    )
    allow_asset_download: bool = True
    revision: str | None = None
    noise_tau: float = 0.0
    reshape_to_2d: bool = True
    eps: float = 1e-5

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_cache_dir", Path(self.model_cache_dir))
        object.__setattr__(
            self, "normalization_stat_path", Path(self.normalization_stat_path)
        )

    def resolve_normalization_stats(self) -> Path:
        if self.normalization_stat_path.is_file():
            return self.normalization_stat_path
        if not self.allow_asset_download:
            raise FileNotFoundError(
                f"RAE normalization statistics are missing: {self.normalization_stat_path}"
            )
        local_root = self.normalization_stat_path.parents[4]
        downloaded = Path(
            hf_hub_download(
                repo_id=RAE_STATS_REPO,
                filename=RAE_STATS_FILE,
                local_dir=local_root,
                repo_type="model",
            )
        )
        if not downloaded.is_file():
            raise FileNotFoundError(f"Failed to download RAE statistics: {downloaded}")
        return downloaded


class RAE(nn.Module):
    """DiLA's RAE encoder path without its image decoder."""

    def __init__(self, config: RAEEncoderConfig) -> None:
        super().__init__()
        self.config = config
        params = dict(config.encoder_params or {})
        params.setdefault("dinov2_path", config.encoder_config_path)
        params.setdefault("model_cache_dir", config.model_cache_dir)
        params.setdefault("revision", config.revision)
        params.setdefault("allow_asset_download", config.allow_asset_download)
        self.encoder = Dinov2withNorm(**params)
        processor = AutoImageProcessor.from_pretrained(
            config.encoder_config_path,
            local_files_only=not config.allow_asset_download,
            use_fast=True,
            cache_dir=str(config.model_cache_dir),
            revision=config.revision,
        )
        self.encoder_mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
        self.encoder_std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
        self.encoder_input_size = config.encoder_input_size
        self.encoder_patch_size = self.encoder.patch_size
        self.latent_dim = self.encoder.hidden_size
        self.output_dim = self.latent_dim
        self.patch_size = self.encoder_patch_size
        stats_path = config.resolve_normalization_stats()
        statistics = torch.load(stats_path, map_location="cpu")
        if not isinstance(statistics, dict):
            raise ValueError(f"RAE statistics must be a mapping: {stats_path}")
        latent_mean, latent_var = prepare_latent_statistics(
            statistics, self.latent_dim
        )
        self.register_buffer("latent_mean", latent_mean, persistent=False)
        self.register_buffer("latent_var", latent_var, persistent=False)

    def noising(self, x: torch.Tensor) -> torch.Tensor:
        noise_sigma = self.config.noise_tau * torch.rand(
            (x.size(0),) + (1,) * (x.ndim - 1), device=x.device
        )
        return x + noise_sigma * torch.randn_like(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        if (height, width) != (self.encoder_input_size, self.encoder_input_size):
            x = F.interpolate(
                x,
                size=(self.encoder_input_size, self.encoder_input_size),
                mode="bicubic",
                align_corners=False,
            )
        x = (x - self.encoder_mean.to(x.device)) / self.encoder_std.to(x.device)
        z = self.encoder(x)
        if self.training and self.config.noise_tau > 0:
            z = self.noising(z)
        if self.config.reshape_to_2d:
            batch, num_patches, channels = z.shape
            height = width = int(num_patches**0.5)
            if height * width != num_patches:
                raise ValueError(f"DINO patch token count is not square: {num_patches}")
            z = z.transpose(1, 2).reshape(batch, channels, height, width)
        mean = self.latent_mean.to(device=z.device, dtype=z.dtype)
        variance = self.latent_var.to(device=z.device, dtype=z.dtype)
        return (z - mean) / torch.sqrt(variance + self.config.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    @property
    def state_shape(self) -> tuple[int, ...] | None:
        if not self.config.reshape_to_2d:
            return None
        if self.encoder_input_size % self.encoder_patch_size:
            return None
        spatial = self.encoder_input_size // self.encoder_patch_size
        return (self.output_dim, spatial, spatial)

    def encode_video(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 5 or observations.shape[2] != 3:
            raise ValueError(
                f"Expected observations with shape [B,T,3,H,W], got {observations.shape}"
            )
        batch_size, seq_len = observations.shape[:2]
        states = self.encode(observations.flatten(0, 1))
        return states.reshape(batch_size, seq_len, *states.shape[1:])

    def train(self, mode: bool = True):
        super().train(False)
        self.encoder.eval()
        return self


# Explicit name used by callers that want to describe the frozen RAE path.
FrozenRAEEncoder = RAE

__all__ = [
    "Dinov2withNorm",
    "FrozenRAEEncoder",
    "RAE",
    "RAEEncoderConfig",
    "prepare_latent_statistics",
    "reshape_latent_stat",
]
