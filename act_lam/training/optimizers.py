"""Configurable optimizers shared by training and downstream adaptation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter], config: Mapping[str, Any]
) -> torch.optim.Optimizer:
    """Build the optimizer selected by ``config.name``."""

    name = str(config.get("name", "adamw")).lower()
    learning_rate = float(config.get("learning_rate", 1.0e-4))
    weight_decay = float(config.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
    if name == "adam":
        return torch.optim.Adam(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=float(config.get("momentum", 0.0)),
            weight_decay=weight_decay,
        )
    raise ValueError(
        "optimizer.name must be one of: adamw, adam, sgd; "
        f"got {name!r}"
    )


__all__ = ["build_optimizer"]
