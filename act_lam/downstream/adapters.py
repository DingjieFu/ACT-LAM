"""Small action-space adapters used by Visual Planning."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class ActionToLatentAdapter(Protocol):
    latent_dim: int

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        ...


class ActionMLP(nn.Module):
    """Map a raw action vector to the LAM latent-action space."""

    def __init__(self, action_dim: int, latent_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        if min(action_dim, latent_dim, hidden_dim) <= 0:
            raise ValueError("Action adapter dimensions must be positive")
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(self.action_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action dimension {self.action_dim}, got {actions.shape[-1]}"
            )
        return self.network(actions)

    forward = encode_actions


def build_action_adapter(
    payload: Mapping[str, Any], device: torch.device
) -> ActionMLP:
    """Construct the ActionMLP embedded in an adapted ACT-LAM checkpoint."""

    metadata = payload.get("adapter")
    state = payload.get("adapter_state")
    if not isinstance(metadata, Mapping) or not isinstance(state, Mapping):
        raise ValueError(
            "Checkpoint does not contain adapter metadata and adapter_state; "
            "use an adapted Visual Planning checkpoint"
        )
    required = ("action_dim", "latent_dim", "hidden_dim")
    if any(name not in metadata for name in required):
        raise ValueError(f"Adapter metadata must contain {required}")
    adapter = ActionMLP(
        int(metadata["action_dim"]),
        int(metadata["latent_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
    ).to(device)
    adapter.load_state_dict(state, strict=True)
    adapter.eval()
    adapter.requires_grad_(False)
    return adapter


__all__ = ["ActionMLP", "ActionToLatentAdapter", "build_action_adapter"]
