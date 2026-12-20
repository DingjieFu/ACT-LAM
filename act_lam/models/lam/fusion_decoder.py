"""Fusion operator (paper Sec. 3.2): f^_{t+1} = Fusion(s^_{t+1}, f_0).

A structure decoder maps the predicted dynamics state s^_{t+1} to 768-d patch
tokens. Each fusion block applies spatial self attention to these tokens and
then a gated cross attention that reads the initial frame feature f_0, which
serves as the visual anchor. An output projection gives f^_{t+1}. There is no
content encoder and no content memory.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class StructureDecoder(nn.Module):
    """Per-patch residual MLP: s^ [.., state_dim] -> patch tokens [.., hidden_dim]."""

    def __init__(self, state_dim: int, hidden_dim: int, output_dim: int, depth: int):
        super().__init__()
        self.input_proj = nn.Linear(state_dim, hidden_dim)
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
        self.output_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, s_hat: Tensor) -> Tensor:
        hidden = self.input_proj(s_hat)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output_proj(hidden)


class FusionBlock(nn.Module):
    """Spatial self attention, gated cross attention to f_0, and an FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm_self = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_query = nn.LayerNorm(hidden_dim)
        self.norm_anchor = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.anchor_gate = nn.Parameter(torch.tensor(-1.0))
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, f0: Tensor) -> Tensor:
        normed = self.norm_self(x)
        attended, _ = self.self_attention(normed, normed, normed, need_weights=False)
        x = x + attended
        # Key and value are normalized separately to match the released checkpoints
        # bit for bit (one shared tensor selects a fused projection kernel).
        attended, _ = self.cross_attention(
            self.norm_query(x), self.norm_anchor(f0), self.norm_anchor(f0), need_weights=False
        )
        x = x + torch.sigmoid(self.anchor_gate) * attended
        return x + self.ffn(self.norm_ffn(x))


class FusionDecoder(nn.Module):
    """Decode s^ [B,T,H,W,state_dim] with anchor f_0 [B,1,H,W,768] into f^ [B,T,H,W,768]."""

    def __init__(
        self,
        state_dim: int = 128,
        feature_dim: int = 768,
        hidden_dim: int = 768,
        structure_depth: int = 2,
        fusion_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim != feature_dim or hidden_dim % num_heads:
            raise ValueError("FusionDecoder hidden_dim must equal feature_dim and be divisible by num_heads")
        self.feature_dim = int(feature_dim)
        self.structure_decoder = StructureDecoder(state_dim, hidden_dim, hidden_dim, structure_depth)
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.spatial_pos, std=0.02)
        self.fusion_blocks = nn.ModuleList([FusionBlock(hidden_dim, num_heads, dropout) for _ in range(fusion_layers)])
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, feature_dim)
        )

    def forward(self, s_hat: Tensor, f0: Tensor) -> Tensor:
        if s_hat.ndim != 5 or f0.ndim != 5:
            raise ValueError("FusionDecoder expects [B,T,H,W,C] tensors")
        batch, time, height, width, _ = s_hat.shape
        if f0.shape[1] != 1 or f0.shape[2:4] != (height, width) or f0.shape[-1] != self.feature_dim:
            raise ValueError("FusionDecoder requires exactly one initial frame anchor f_0")
        x = self.structure_decoder(s_hat).reshape(batch * time, height * width, -1)
        pos = self.spatial_pos.expand(1, height * width, -1)
        x = x + pos
        anchor = f0[:, 0].reshape(batch, height * width, -1) + pos
        anchor = anchor[:, None].expand(batch, time, height * width, -1).reshape(batch * time, height * width, -1)
        for block in self.fusion_blocks:
            x = block(x, anchor)
        return self.output_proj(x).reshape(batch, time, height, width, -1)


__all__ = ["FusionDecoder"]
