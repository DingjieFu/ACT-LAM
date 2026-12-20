"""Generic RGB-to-state representation adapters for LAM models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn


@runtime_checkable
class VisualEncoder(Protocol):
    """Contract implemented by every external visual encoder."""

    output_dim: int

    def encode_video(self, observations: torch.Tensor) -> torch.Tensor:
        """Encode video observations into video states."""


@runtime_checkable
class VisualDecoder(Protocol):
    """Contract implemented by decoders used for RGB visualization."""

    def decode_video(self, states: torch.Tensor) -> torch.Tensor:
        """Decode a state batch or video into RGB tensors."""


class RepresentationError(RuntimeError):
    """Raised when a visual representation cannot process a state tensor."""


class RepresentationDecodeUnavailable(RepresentationError):
    """Raised when state-to-RGB visualization is not configured."""


class VisualRepresentation(nn.Module):
    """Base class for the representation boundary used by training/evaluation."""

    mode: str

    @property
    def state_channels(self) -> int:
        raise NotImplementedError

    @property
    def state_shape(self) -> tuple[int, ...] | None:
        raise NotImplementedError

    @property
    def rgb_visualization_available(self) -> bool:
        raise NotImplementedError

    def encode_video(self, observations: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode_video(self, states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "state_channels": self.state_channels,
            "state_shape": (
                list(self.state_shape) if self.state_shape is not None else None
            ),
            "rgb_visualization_available": self.rgb_visualization_available,
        }


class FeatureRepresentation(VisualRepresentation):
    """Representation backed by any frozen encoder with the VisualEncoder API."""

    mode = "feature"

    def __init__(
        self,
        encoder: VisualEncoder,
        decoder: VisualDecoder | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(getattr(encoder, "output_dim", None), int):
            raise TypeError("Feature encoder must expose integer output_dim")
        if not callable(getattr(encoder, "encode_video", None)):
            raise TypeError("Feature encoder must implement encode_video()")
        if decoder is not None and not callable(
            getattr(decoder, "decode_video", None)
        ):
            raise TypeError("Feature decoder must implement decode_video()")
        self.encoder = encoder
        self.decoder = decoder
        self._state_shape: tuple[int, ...] | None = None
        declared_shape = getattr(self.encoder, "state_shape", None)
        if callable(declared_shape):
            declared_shape = declared_shape()
        if declared_shape is not None:
            self._state_shape = tuple(int(value) for value in declared_shape)
        if callable(getattr(self.encoder, "eval", None)):
            self.encoder.eval()
        if callable(getattr(self.encoder, "requires_grad_", None)):
            self.encoder.requires_grad_(False)
        if isinstance(self.decoder, nn.Module):
            self.decoder.eval()
            self.decoder.requires_grad_(False)

    @property
    def state_channels(self) -> int:
        return int(self.encoder.output_dim)

    @property
    def state_shape(self) -> tuple[int, ...] | None:
        return self._state_shape

    @property
    def rgb_visualization_available(self) -> bool:
        return self.decoder is not None

    @torch.no_grad()
    def encode_video(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 5 or observations.shape[2] != 3:
            raise ValueError(
                "Expected observations with shape [B,T,3,H,W], got "
                f"{tuple(observations.shape)}"
            )
        states = self.encoder.encode_video(observations)
        if states.ndim != 5 or states.shape[:2] != observations.shape[:2]:
            raise ValueError(
                "Visual encoder must return [B,T,C,H,W], got "
                f"{tuple(states.shape)}"
            )
        if states.shape[2] != self.state_channels:
            raise ValueError(
                f"Encoder returned {states.shape[2]} channels, expected "
                f"{self.state_channels}"
            )
        self._state_shape = tuple(int(value) for value in states.shape[2:])
        return states

    def decode_video(self, states: torch.Tensor) -> torch.Tensor:
        if self.decoder is None:
            raise RepresentationDecodeUnavailable(
                "Feature representation has no RGB decoder configured"
            )
        if states.ndim not in {4, 5} or states.shape[-3] != self.state_channels:
            raise ValueError(
                "Expected state tensor [N,C,H,W] or [B,T,C,H,W], got "
                f"{tuple(states.shape)}"
            )
        return self.decoder.decode_video(states)


def build_representation(
    cfg: DictConfig | Mapping[str, Any],
    device: torch.device,
    *,
    rank: int = 0,
    need_decoder: bool = False,
) -> VisualRepresentation:
    """Build a representation without hard-coding any encoder class."""

    representation_cfg = cfg.get("representation") or {}
    mode = str(representation_cfg.get("mode", "feature")).lower()
    if mode != "feature":
        raise ValueError(
            f"Unsupported representation.mode={mode!r}; ACT-LAM uses 'feature'"
        )

    encoder_cfg = cfg.get("encoder")
    if encoder_cfg is None:
        raise ValueError("Feature representation requires an encoder config")
    encoder = instantiate(encoder_cfg)
    if callable(getattr(encoder, "to", None)):
        encoder = encoder.to(device)
    if callable(getattr(encoder, "eval", None)):
        encoder.eval()
    decoder = None
    if need_decoder and rank == 0:
        decoder_cfg = cfg.get("decoder")
        if decoder_cfg is not None:
            decoder = instantiate(decoder_cfg)
            if callable(getattr(decoder, "to", None)):
                decoder = decoder.to(device)
            if callable(getattr(decoder, "eval", None)):
                decoder.eval()
    return FeatureRepresentation(encoder, decoder).to(device)


__all__ = [
    "FeatureRepresentation",
    "RepresentationDecodeUnavailable",
    "RepresentationError",
    "VisualDecoder",
    "VisualEncoder",
    "VisualRepresentation",
    "build_representation",
]
