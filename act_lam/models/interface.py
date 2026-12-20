"""Output containers and stage names shared by training, evaluation and downstream code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch


# ACT-LAM is pretrained with teacher forcing only. ``adaptation`` names the
# VP2 joint finetuning of the ActionMLP and the FDM.
TRAINING_STAGES = ("teacher_forcing", "adaptation")


def canonical_training_stage(stage: str) -> str:
    value = str(stage).strip().lower()
    if value not in TRAINING_STAGES:
        raise ValueError(f"Unknown training stage {stage!r}; expected one of {TRAINING_STAGES}")
    return value


@dataclass
class TrainingOutput:
    loss: torch.Tensor
    losses: Mapping[str, torch.Tensor] = field(default_factory=dict)
    predictions: Mapping[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class RolloutOutput:
    rollout_states: torch.Tensor
    latent_actions: torch.Tensor | None = None
    rollout_deltas: torch.Tensor | None = None
    metrics: Mapping[str, torch.Tensor] = field(default_factory=dict)


def capabilities(model: object) -> list[str]:
    names: list[str] = []
    if callable(getattr(model, "get_latent_actions", None)):
        names.append("latent_action")
    if callable(getattr(model, "rollout_from_context", None)):
        names.append("rollout")
    return names


__all__ = [
    "RolloutOutput",
    "TRAINING_STAGES",
    "TrainingOutput",
    "canonical_training_stage",
    "capabilities",
]
