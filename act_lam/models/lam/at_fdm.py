"""Action Token FDM, F_theta (paper Sec. 3.2, Eqs. 7 to 9).

    Delta s^_t = F_theta(s_t, z_t),   s^_{t+1} = s_t + Delta s^_t      (Eq. 2)

The latent action is projected to an action token a^0_t = f_proj(z_t) that is
updated together with the state patch tokens in L Action Conditioning Blocks:

    [s~, a~]  = SA([s^l, a^l])                     spatial self attention (Eq. 7)
    s~        = s~ + CausalTemporalAttention(s~)   over the frame prefix
    gamma, beta = h(a~)
    s         = s~ + sigmoid(g^l) * (gamma * LN(s~) + beta)              (Eq. 8)
    s^{l+1}   = s + FFN_s(LN(s))
    a^{l+1}   = a~ + FFN_a(LN(a~))                                       (Eq. 9)

After the last block the action token is added to every patch token and the
result is projected to the residual Delta s^_t. The temporal attention is
causal, so the prediction for step t reads only states and actions up to t.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _attend(attention: nn.MultiheadAttention, norm: nn.LayerNorm, x: Tensor, mask: Tensor | None = None) -> Tensor:
    # q, k and v are normalized separately on purpose. Passing one tensor three
    # times makes PyTorch use a fused kernel whose results differ at the 1e-5
    # level from the released checkpoints.
    out, _ = attention(norm(x), norm(x), norm(x), attn_mask=mask, need_weights=False)
    return out


def _ffn(hidden_dim: int, multiplier: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim * multiplier),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim * multiplier, hidden_dim),
        nn.Dropout(dropout),
    )


class ActionConditioningBlock(nn.Module):
    """One ACB: joint state/action self attention, action modulation, and two FFNs."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        attention_dropout: float,
        ffn_multiplier: int,
        gate_init: float,
    ):
        super().__init__()
        self.norm_sa = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=attention_dropout, batch_first=True)
        self.norm_temporal = nn.LayerNorm(hidden_dim)
        self.temporal_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=attention_dropout, batch_first=True
        )
        self.norm_h = nn.LayerNorm(hidden_dim)
        self.h = nn.Linear(hidden_dim, hidden_dim * 2)  # modulation function h(.) -> (gamma, beta)
        self.g = nn.Parameter(torch.tensor(float(gate_init)))  # learnable scalar gate g^l
        self.norm_s = nn.LayerNorm(hidden_dim)  # LN in Eq. 8, also the FFN_s pre-norm
        self.ffn_s = _ffn(hidden_dim, ffn_multiplier, dropout)
        self.norm_a = nn.LayerNorm(hidden_dim)
        self.ffn_a = _ffn(hidden_dim, ffn_multiplier, dropout)

    def forward(self, s: Tensor, a: Tensor, causal_mask: Tensor) -> tuple[Tensor, Tensor]:
        """s: [B,T,P,D] state patch tokens, a: [B,T,1,D] action tokens."""

        batch, time, patch_count, hidden_dim = s.shape
        tokens = torch.cat((s, a), dim=2).reshape(batch * time, patch_count + 1, hidden_dim)
        tokens = tokens + _attend(self.self_attention, self.norm_sa, tokens)
        s_tilde = tokens[:, :-1].reshape(batch, time, patch_count, hidden_dim)
        a_tilde = tokens[:, -1:].reshape(batch, time, 1, hidden_dim)

        temporal = s_tilde.permute(0, 2, 1, 3).reshape(batch * patch_count, time, hidden_dim)
        attended = _attend(self.temporal_attention, self.norm_temporal, temporal, causal_mask)
        s_tilde = (temporal + attended).reshape(batch, patch_count, time, hidden_dim).permute(0, 2, 1, 3)

        gamma, beta = self.h(self.norm_h(a_tilde[:, :, 0])).chunk(2, dim=-1)
        s_next = s_tilde + torch.sigmoid(self.g) * (gamma[:, :, None] * self.norm_s(s_tilde) + beta[:, :, None])
        s_next = s_next + self.ffn_s(self.norm_s(s_next))
        a_next = a_tilde + self.ffn_a(self.norm_a(a_tilde))
        return s_next, a_next


class ActionTokenFDM(nn.Module):
    """Delta s^ = F_theta(s, z) for state sequences s [B,T,H,W,C] and actions z [B,T,d_z]."""

    def __init__(
        self,
        state_dim: int = 128,
        action_dim: int = 256,
        hidden_dim: int = 384,
        depth: int = 4,
        num_heads: int = 8,
        head_dim: int = 48,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        ffn_multiplier: int = 4,
        spatial_size: int = 16,
        max_sequence_length: int = 64,
        gate_init: float = -1.0,
    ):
        super().__init__()
        if hidden_dim % num_heads or head_dim * num_heads != hidden_dim:
            raise ValueError("FDM hidden_dim must equal num_heads * head_dim")
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.spatial_size = int(spatial_size)
        self.max_sequence_length = int(max_sequence_length)
        self.state_embed = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * ffn_multiplier),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_multiplier, hidden_dim),
        )
        self.f_proj = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * ffn_multiplier),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_multiplier, hidden_dim),
        )
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, spatial_size * spatial_size, hidden_dim))
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_sequence_length, 1, hidden_dim))
        nn.init.normal_(self.spatial_pos, std=0.02)
        nn.init.normal_(self.temporal_pos, std=0.02)
        self.blocks = nn.ModuleList(
            [
                ActionConditioningBlock(hidden_dim, num_heads, dropout, attention_dropout, ffn_multiplier, gate_init)
                for _ in range(depth)
            ]
        )
        self.to_delta_s = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, state_dim),
        )

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, s: Tensor, z: Tensor) -> Tensor:
        if s.ndim != 5 or z.ndim != 3:
            raise ValueError("ActionTokenFDM expects s [B,T,H,W,C] and z [B,T,d_z]")
        batch, time, height, width, channels = s.shape
        if z.shape[:2] != (batch, time):
            raise ValueError("ActionTokenFDM state/action time dimensions must match")
        if channels != self.state_dim or (height, width) != (self.spatial_size, self.spatial_size):
            raise ValueError("ActionTokenFDM received an unexpected state shape")
        if time > self.max_sequence_length:
            raise ValueError("ActionTokenFDM sequence exceeds max_sequence_length")
        patch_count = height * width
        s_tokens = self.state_embed(s.reshape(batch, time, patch_count, channels))
        a = self.f_proj(z).unsqueeze(2)  # a^0_t = f_proj(z_t)
        s_tokens = s_tokens + self.spatial_pos + self.temporal_pos[:, :time]
        a = a + self.temporal_pos[:, :time]
        mask = self._causal_mask(time, s_tokens.device)
        for block in self.blocks:
            s_tokens, a = block(s_tokens, a, mask)
        s_tokens = s_tokens + a.expand(-1, -1, patch_count, -1)
        return self.to_delta_s(s_tokens).reshape(batch, time, height, width, self.state_dim)

    def predict_last(self, s_prefix: Tensor, z_prefix: Tensor) -> Tensor:
        """Delta s^ for the last step of a causal prefix, used by autoregressive rollout."""

        if s_prefix.shape[1] != z_prefix.shape[1]:
            raise ValueError("ActionTokenFDM prefix lengths must match")
        return self.forward(s_prefix, z_prefix)[:, -1:]


__all__ = ["ActionTokenFDM"]
