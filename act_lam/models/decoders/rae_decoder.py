"""Frozen DiLA-compatible RAE decoder for state-space visualization."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoConfig, AutoImageProcessor

from ..encoders.dinov2 import prepare_latent_statistics
from .utils import ViTMAEConfig
from .vit_mae import GeneralDecoder


DEFAULT_DINO_PATH = "facebook/dinov2-with-registers-base"
DEFAULT_DECODER_CONFIG = "configs/decoder/ViTXL"
RAE_STATS_REPO = "nyu-visionx/RAE-collections"
RAE_STATS_FILE = "stats/dinov2/wReg_base/imagenet1k/stat.pt"
RAE_DECODER_FILE = "decoders/dinov2/wReg_base/ViTXL/dinov2_decoder.pt"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_local_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    value = Path(path).expanduser()
    if value.is_absolute() or value.exists():
        return str(value)
    candidate = _repo_root() / value
    return str(candidate) if candidate.exists() else str(value)


def _load_decoder_config(
    config_path: str | Path | None,
    *,
    feature_dim: int,
    image_size: int,
    patch_size: int,
    allow_asset_download: bool,
    model_cache_dir: str | Path | None,
    revision: str | None,
) -> Any:
    """Load DiLA's config and override dimensions derived from the encoder."""

    resolved = _resolve_local_path(config_path)
    if resolved is None:
        config = ViTMAEConfig(
            hidden_size=feature_dim,
            image_size=image_size,
            patch_size=patch_size,
            decoder_hidden_size=1152,
            decoder_num_hidden_layers=28,
            decoder_num_attention_heads=16,
            decoder_intermediate_size=4096,
        )
    else:
        load_kwargs = {
            "revision": revision,
            **({"cache_dir": str(model_cache_dir)} if model_cache_dir else {}),
        }
        try:
            config = AutoConfig.from_pretrained(
                resolved,
                local_files_only=True,
                **load_kwargs,
            )
        except (OSError, ValueError, AttributeError):
            if not allow_asset_download:
                raise
            config = AutoConfig.from_pretrained(
                resolved,
                local_files_only=False,
                **load_kwargs,
            )

    config.hidden_size = feature_dim
    config.patch_size = patch_size
    config.image_size = image_size
    return config


class RAEDecoder(nn.Module):
    """Decode normalized DINO/RAE patch states back to RGB images.

    This is the decoder half of DiLA's ``RAE`` wrapper. The decoder is frozen
    and intended for validation-time visualization; it is not part of the
    any LAM optimizer. Inputs are normalized state maps produced by
    :class:`act_lam.models.encoders.dinov2.RAE`.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        encoder_config_path: str = DEFAULT_DINO_PATH,
        encoder_input_size: int = 224,
        encoder_patch_size: int = 14,
        decoder_config_path: str | Path | None = DEFAULT_DECODER_CONFIG,
        decoder_patch_size: int = 16,
        pretrained_decoder_path: str | Path | None = None,
        decoder_cache_dir: str | Path | None = None,
        normalization_stat_path: str | Path | None = None,
        model_cache_dir: str | Path | None = None,
        allow_asset_download: bool = True,
        revision: str | None = None,
        require_pretrained: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if feature_dim <= 0 or encoder_input_size <= 0 or decoder_patch_size <= 0:
            raise ValueError("Decoder dimensions must be positive")
        if encoder_input_size % encoder_patch_size:
            raise ValueError(
                "encoder_input_size must be divisible by encoder_patch_size"
            )

        processor_kwargs = {
            "local_files_only": not allow_asset_download,
            "use_fast": True,
            **({"cache_dir": str(model_cache_dir)} if model_cache_dir else {}),
            "revision": revision,
        }
        processor = AutoImageProcessor.from_pretrained(
            encoder_config_path,
            **processor_kwargs,
        )
        self.register_buffer(
            "encoder_mean",
            torch.tensor(processor.image_mean).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "encoder_std",
            torch.tensor(processor.image_std).view(1, 3, 1, 1),
            persistent=False,
        )

        self.feature_dim = int(feature_dim)
        self.encoder_input_size = int(encoder_input_size)
        self.encoder_patch_size = int(encoder_patch_size)
        self.decoder_patch_size = int(decoder_patch_size)
        self.eps = float(eps)
        self.base_patches = (
            self.encoder_input_size // self.encoder_patch_size
        ) ** 2  # DINOv2-with-registers-base has patch size 14.
        if self.base_patches <= 0:
            raise ValueError("Invalid decoder patch grid")
        self.output_size = self.decoder_patch_size * int(self.base_patches**0.5)

        if normalization_stat_path is None:
            stats_path = None
        else:
            stats_path = Path(normalization_stat_path).expanduser()
            if not stats_path.is_file():
                if not allow_asset_download:
                    raise FileNotFoundError(
                        f"RAE normalization statistics do not exist: {stats_path}"
                    )
                stats_path = Path(
                    hf_hub_download(
                        repo_id=RAE_STATS_REPO,
                        filename=RAE_STATS_FILE,
                        local_dir=str(stats_path.parents[4]),
                        repo_type="model",
                    )
                )

        if stats_path is None:
            latent_mean = torch.zeros(1, feature_dim, 1, 1)
            latent_var = torch.ones(1, feature_dim, 1, 1)
        else:
            statistics = torch.load(stats_path, map_location="cpu")
            if not isinstance(statistics, dict):
                raise ValueError(f"RAE statistics must be a mapping: {stats_path}")
            latent_mean, latent_var = prepare_latent_statistics(
                statistics, feature_dim
            )
        self.register_buffer("latent_mean", latent_mean, persistent=False)
        self.register_buffer("latent_var", latent_var, persistent=False)

        config = _load_decoder_config(
            decoder_config_path,
            feature_dim=feature_dim,
            image_size=self.output_size,
            patch_size=self.decoder_patch_size,
            allow_asset_download=allow_asset_download,
            model_cache_dir=model_cache_dir,
            revision=revision,
        )
        self.decoder = GeneralDecoder(config, num_patches=self.base_patches)

        decoder_path = (
            Path(pretrained_decoder_path).expanduser()
            if pretrained_decoder_path is not None
            else None
        )
        if decoder_path is None or not decoder_path.is_file():
            if allow_asset_download:
                decoder_path = self._download_decoder(
                    decoder_path=decoder_path,
                    decoder_cache_dir=decoder_cache_dir,
                    normalization_stat_path=normalization_stat_path,
                    model_cache_dir=model_cache_dir,
                )
            elif require_pretrained:
                missing = pretrained_decoder_path or RAE_DECODER_FILE
                raise FileNotFoundError(
                    f"Pretrained RAE decoder is missing and downloads are disabled: {missing}"
                )
            else:
                warnings.warn(
                    "RAE decoder weights are missing; using random initialization.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if decoder_path is not None and decoder_path.is_file():
            self._load_weights(decoder_path)

        self.requires_grad_(False)
        self.eval()

    def _load_weights(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        state = payload
        if isinstance(payload, dict):
            for key in ("state_dict", "model", "decoder"):
                candidate = payload.get(key)
                if isinstance(candidate, dict):
                    state = candidate
                    break
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported decoder checkpoint format: {path}")
        if all(str(key).startswith("decoder.") for key in state):
            state = {
                str(key)[len("decoder.") :]: value for key, value in state.items()
            }
        missing, unexpected = self.decoder.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} decoder keys when loading {path}: {missing[:8]}"
            )
        if unexpected:
            warnings.warn(
                f"Ignoring {len(unexpected)} unexpected decoder keys from {path}",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def _download_decoder(
        *,
        decoder_path: Path | None,
        decoder_cache_dir: str | Path | None,
        normalization_stat_path: str | Path | None,
        model_cache_dir: str | Path | None,
    ) -> Path:
        """Download the matching frozen RAE decoder and return its local path."""

        if decoder_cache_dir is not None:
            cache_root = Path(decoder_cache_dir).expanduser()
        elif normalization_stat_path is not None:
            # .../rae/stats/dinov2/.../stat.pt -> .../rae
            cache_root = Path(normalization_stat_path).expanduser().parents[4]
        elif model_cache_dir is not None:
            cache_root = Path(model_cache_dir).expanduser().parent / "rae"
        else:
            cache_root = _repo_root() / "pretrained"
        cache_root.mkdir(parents=True, exist_ok=True)

        downloaded = Path(
            hf_hub_download(
                repo_id=RAE_STATS_REPO,
                filename=RAE_DECODER_FILE,
                local_dir=str(cache_root),
                repo_type="model",
            )
        )
        if not downloaded.is_file():
            raise FileNotFoundError(
                f"Hugging Face reported a decoder path that does not exist: {downloaded}"
            )
        if decoder_path is not None and decoder_path != downloaded:
            warnings.warn(
                f"Requested decoder path {decoder_path} was missing; using downloaded "
                f"asset at {downloaded} instead.",
                RuntimeWarning,
                stacklevel=2,
            )
        return downloaded

    def decode(self, states: torch.Tensor) -> torch.Tensor:
        """Decode ``[B,C,H,W]`` normalized states into RGB ``[B,3,H',W']``."""

        if states.ndim != 4:
            raise ValueError(
                f"Expected states with shape [B,C,H,W], got {tuple(states.shape)}"
            )
        batch, channels, height, width = states.shape
        if channels != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} state channels, got {channels}"
            )
        if height != width or int(height**0.5) ** 2 != height:
            raise ValueError(
                f"Decoder expects a square patch grid, got {(height, width)}"
            )

        latent_mean = self.latent_mean.to(states.device, dtype=states.dtype)
        latent_var = self.latent_var.to(states.device, dtype=states.dtype)
        states = states * torch.sqrt(latent_var + self.eps) + latent_mean
        tokens = states.flatten(2).transpose(1, 2)
        patchified = self.decoder(tokens, drop_cls_token=False).logits
        images = self.decoder.unpatchify(
            patchified, original_image_size=(self.output_size, self.output_size)
        )
        mean = self.encoder_mean.to(images.device, dtype=images.dtype)
        std = self.encoder_std.to(images.device, dtype=images.dtype)
        return images * std + mean

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.decode(states)

    def decode_video(self, states: torch.Tensor) -> torch.Tensor:
        """Decode ``[B,T,C,H,W]`` states into ``[B,T,3,H',W']`` images."""

        if states.ndim == 4:
            return self.decode(states)
        if states.ndim != 5:
            raise ValueError(
                f"Expected video states [B,T,C,H,W], got {tuple(states.shape)}"
            )
        batch, seq_len = states.shape[:2]
        decoded = self.decode(states.flatten(0, 1))
        return decoded.reshape(batch, seq_len, *decoded.shape[1:])

    def train(self, mode: bool = True):
        super().train(False)
        self.decoder.eval()
        return self


# Naming used by some DiLA scripts and a convenient explicit alias for callers.
FrozenRAEDecoder = RAEDecoder
