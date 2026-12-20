"""Lazy public exports for ACT-LAM model components.

Importing the package must not initialize Transformers, DINOv2, or the RAE
decoder. Those dependencies are loaded only when a concrete component is
requested by a config or by an explicit import.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS = {
    "Dinov2withNorm": ("act_lam.models.encoders", "Dinov2withNorm"),
    "FrozenRAEEncoder": ("act_lam.models.encoders", "FrozenRAEEncoder"),
    "RAE": ("act_lam.models.encoders", "RAE"),
    "RAEEncoderConfig": ("act_lam.models.encoders", "RAEEncoderConfig"),
    "FrozenRAEDecoder": ("act_lam.models.decoders", "FrozenRAEDecoder"),
    "RAEDecoder": ("act_lam.models.decoders", "RAEDecoder"),
    "build_lam": ("act_lam.models.lam", "build_lam"),
    "FeatureRepresentation": ("act_lam.models.representation", "FeatureRepresentation"),
    "RepresentationDecodeUnavailable": (
        "act_lam.models.representation",
        "RepresentationDecodeUnavailable",
    ),
    "VisualRepresentation": ("act_lam.models.representation", "VisualRepresentation"),
    "build_representation": ("act_lam.models.representation", "build_representation"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value
