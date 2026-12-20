"""Action Query IDM, I_phi (paper Sec. 3.2, Eqs. 4 to 6).

    Delta s_t = s_{t+1} - s_t
    E_t       = TransitionEncoder(Delta s_t) + spatial position     [P, d_e]
    A_t       = Softmax((Q W_q)(E_t W_k)^T / sqrt(d_k))               [M, P]
    H_t       = A_t (E_t W_v)                                         [M, d_e]
    H~_t      = TemporalMixer(QueryMixer(H_t))
    alpha_t   = Softmax(g(H~_t)),  C_t = f_query(H~_t)
    z_t       = f_action(alpha_t^T C_t)                               [d_z]

Each of the M action queries attends only to the P transition patch tokens
(action-to-patch attention, an M x P map). The attention logits are computed
per head and the softmax maps are averaged over heads before they are applied
to a single value projection.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ChannelLayerNorm3d(nn.Module):
    """LayerNorm over the channel axis of a [B,C,T,H,W] tensor."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 4, 1)
        x = self.norm(x)
        return x.permute(0, 4, 1, 2, 3).contiguous()


class TransitionBlock(nn.Module):
    """Local 3x3x3 depthwise transition convolution followed by a token FFN."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.depthwise = nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.pointwise = nn.Conv3d(hidden_dim, hidden_dim, kernel_size=1)
        self.norm = ChannelLayerNorm3d(hidden_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        local = self.pointwise(self.depthwise(x))
        x = x + torch.nn.functional.silu(self.norm(local))
        tokens = x.permute(0, 2, 3, 4, 1).contiguous()
        tokens = tokens + self.ffn(tokens)
        return tokens.permute(0, 4, 1, 2, 3).contiguous()


class TransitionEncoder(nn.Module):
    """Lightweight transition encoder: Delta s_t [B,C,T,H,W] -> patch features [B,d_e,T,H,W]."""

    def __init__(self, state_dim: int, hidden_dim: int, depth: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(state_dim, hidden_dim, kernel_size=1),
            ChannelLayerNorm3d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([TransitionBlock(hidden_dim, dropout) for _ in range(depth)])

    def forward(self, delta_s: Tensor) -> Tensor:
        x = self.stem(delta_s)
        for block in self.blocks:
            x = block(x)
        return x


class ActionQueryIDM(nn.Module):
    """z_t = I_phi(s_t, s_{t+1}), computed from Delta s_t = s_{t+1} - s_t."""

    def __init__(
        self,
        state_dim: int = 128,
        hidden_dim: int = 384,
        action_dim: int = 256,
        num_queries: int = 8,
        num_heads: int = 8,
        transition_depth: int = 3,
        query_mixer_layers: int = 2,
        temporal_mixer_layers: int = 2,
        temporal_context_radius: int = 1,
        spatial_size: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("IDM hidden_dim must be divisible by num_heads")
        if num_queries <= 0:
            raise ValueError("IDM num_queries must be positive")
        if query_mixer_layers < 0 or temporal_mixer_layers < 0:
            raise ValueError("IDM mixer depths must be non-negative")
        if temporal_context_radius < 0:
            raise ValueError("IDM temporal_context_radius must be non-negative")
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)  # d_e
        self.action_dim = int(action_dim)  # d_z
        self.num_queries = int(num_queries)  # M
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads  # d_k
        self.temporal_mixer_layers = int(temporal_mixer_layers)
        self.temporal_context_radius = int(temporal_context_radius)
        self.spatial_size = int(spatial_size)

        self.transition_encoder = TransitionEncoder(state_dim, hidden_dim, transition_depth, dropout)
        self.spatial_pos = nn.Parameter(torch.zeros(1, spatial_size * spatial_size, hidden_dim))
        nn.init.normal_(self.spatial_pos, std=0.02)
        self.action_queries = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)  # Q
        self.w_q = nn.Linear(hidden_dim, hidden_dim)
        self.w_k = nn.Linear(hidden_dim, hidden_dim)
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query_mixer = nn.TransformerEncoder(self._mixer_layer(hidden_dim, num_heads, dropout), query_mixer_layers)
        self.temporal_mixer = nn.TransformerEncoder(
            self._mixer_layer(hidden_dim, num_heads, dropout), temporal_mixer_layers
        )
        # Gated aggregation (Eqs. 5 and 6).
        self.f_query = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, action_dim),
            nn.SiLU(),
            nn.Linear(action_dim, action_dim),
        )
        self.g = nn.Linear(hidden_dim, 1)
        self.f_action = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, action_dim * 2),
            nn.GELU(),
            nn.Linear(action_dim * 2, action_dim),
        )

    @staticmethod
    def _mixer_layer(hidden_dim: int, num_heads: int, dropout: float) -> nn.TransformerEncoderLayer:
        return nn.TransformerEncoderLayer(
            hidden_dim,
            num_heads,
            hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def action_to_patch_attention(self, e: Tensor) -> Tensor:
        """A_t: [B*T, M, P], averaged over attention heads."""

        batch_time, patch_count, _ = e.shape
        queries = self.action_queries.unsqueeze(0).expand(batch_time, -1, -1)
        q = self.w_q(queries).reshape(batch_time, self.num_queries, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.w_k(e).reshape(batch_time, patch_count, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        return torch.softmax(logits, dim=-1).mean(dim=1)

    def _mix(self, h: Tensor, batch: int, time: int) -> Tensor:
        """Query mixer over the M queries, then a local temporal mixer over T."""

        h = self.query_mixer(h)
        if self.temporal_mixer_layers:
            h = h.reshape(batch, time, self.num_queries, self.hidden_dim)
            h = h.permute(0, 2, 1, 3).reshape(batch * self.num_queries, time, self.hidden_dim)
            positions = torch.arange(time, device=h.device)
            outside_radius = (positions[:, None] - positions[None, :]).abs() > self.temporal_context_radius
            h = self.temporal_mixer(h, mask=outside_radius)
            h = h.reshape(batch, self.num_queries, time, self.hidden_dim)
            h = h.permute(0, 2, 1, 3).reshape(batch * time, self.num_queries, self.hidden_dim)
        return h

    def gated_aggregation(self, h_tilde: Tensor) -> Tensor:
        """z_t = f_action(alpha_t^T C_t) with alpha_t = Softmax(g(H~_t))."""

        c = self.f_query(h_tilde)
        alpha = torch.softmax(self.g(h_tilde).squeeze(-1), dim=-1)
        return self.f_action((c * alpha.unsqueeze(-1)).sum(dim=1))

    def forward(self, delta_s: Tensor, return_attention: bool = False):
        """delta_s: [B,T,H,W,C] -> z: [B,T,d_z] (and A: [B,T,M,H,W] if requested)."""

        if delta_s.ndim != 5:
            raise ValueError("ActionQueryIDM expects delta_s with shape [B,T,H,W,C]")
        batch, time, height, width, channels = delta_s.shape
        if channels != self.state_dim:
            raise ValueError(f"ActionQueryIDM expected state_dim={self.state_dim}, got {channels}")
        if (height, width) != (self.spatial_size, self.spatial_size):
            raise ValueError("ActionQueryIDM received an unexpected spatial size")
        x = self.transition_encoder(delta_s.permute(0, 4, 1, 2, 3).contiguous())
        e = x.permute(0, 2, 3, 4, 1).reshape(batch * time, height * width, self.hidden_dim)
        e = e + self.spatial_pos
        attention = self.action_to_patch_attention(e)
        h = torch.bmm(attention, self.w_v(e))
        h_tilde = self._mix(h, batch, time)
        z = self.gated_aggregation(h_tilde).reshape(batch, time, self.action_dim)
        if return_attention:
            return z, attention.reshape(batch, time, self.num_queries, height, width)
        return z


__all__ = ["ActionQueryIDM"]
