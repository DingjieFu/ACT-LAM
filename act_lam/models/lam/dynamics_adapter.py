"""Dynamics adapter A (paper Sec. 3.1): s_t = A(f_t).

Maps each frozen DINOv2 patch feature f_t (768-d) to a compact dynamics state
s_t (128-d) with a per-patch residual MLP. Inverse and forward dynamics both
operate on s_t.
"""

from __future__ import annotations

from torch import Tensor, nn


class DynamicsAdapter(nn.Module):
    """Per-patch residual MLP: f_t [B,T,H,W,768] -> s_t [B,T,H,W,128]."""

    def __init__(self, feature_dim: int = 768, hidden_dim: int = 384, state_dim: int = 128, depth: int = 3):
        super().__init__()
        if depth < 0:
            raise ValueError("Dynamics adapter depth must be non-negative")
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(depth)
            ]
        )
        self.output_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, state_dim))

    def forward(self, f: Tensor) -> Tensor:
        if f.ndim != 5:
            raise ValueError("DynamicsAdapter expects f with shape [B,T,H,W,C]")
        hidden = self.input_proj(f)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output_proj(hidden)


__all__ = ["DynamicsAdapter"]
