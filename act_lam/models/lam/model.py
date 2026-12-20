"""ACT-LAM: action-centric latent action model (paper Sec. 3, Fig. 2).

Notation follows the paper. Tensors inside the model are channels last.

    f_t        frozen DINOv2 patch features                     [B,T,H,W,768]
    s_t        dynamics state, s_t = A(f_t)                      [B,T,H,W,128]
    Delta s_t  state transition, s_{t+1} - s_t                   [B,T-1,H,W,128]
    z_t        latent action, z_t = I_phi(Delta s_t)             [B,T-1,256]
    Delta s^_t predicted transition, F_theta(s_t, z_t)
    s^_{t+1}   s_t + Delta s^_t
    f^_{t+1}   Fusion(s^_{t+1}, f_0)

Public methods take features channels first, [B,T,768,H,W], which is the
layout produced by ``act_lam.models.representation``.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from ..interface import RolloutOutput, TrainingOutput, canonical_training_stage
from .aq_idm import ActionQueryIDM
from .at_fdm import ActionTokenFDM
from .dynamics_adapter import DynamicsAdapter
from .fusion_decoder import FusionDecoder
from .losses import (
    action_consistency_loss,
    action_norm_loss,
    grid_loss,
    reconstruction_loss,
    symmetry_loss,
    variance_loss,
)


DEFAULT_LOSS_WEIGHTS = {
    "rec": 2.0,
    "grid": 0.05,
    "act": 0.05,
    "l2": 0.0001,
    "sym": 0.001,
    "var": 0.01,
}


class ACTLAM(nn.Module):
    model_name = "act_lam"

    def __init__(
        self,
        *,
        dynamics_adapter: DynamicsAdapter,
        idm: ActionQueryIDM,
        fdm: ActionTokenFDM,
        decoder: FusionDecoder,
        feature_dim: int = 768,
        spatial_size: int = 16,
        state_dim: int = 128,
        action_dim: int = 256,
        loss_weights: Mapping[str, float] | None = None,
    ):
        super().__init__()
        self.dynamics_adapter = dynamics_adapter  # A
        self.idm = idm  # I_phi
        self.fdm = fdm  # F_theta
        self.decoder = decoder  # fusion operator
        self.feature_dim = int(feature_dim)
        self.spatial_size = int(spatial_size)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.loss_weights = dict(DEFAULT_LOSS_WEIGHTS)
        if loss_weights is not None:
            unknown = set(loss_weights) - set(self.loss_weights)
            if unknown:
                raise ValueError(f"Unsupported loss weights: {sorted(unknown)}; expected {sorted(self.loss_weights)}")
            self.loss_weights.update({key: float(value) for key, value in loss_weights.items()})

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _channels_last(x: Tensor) -> Tensor:
        return x.permute(0, 1, 3, 4, 2).contiguous()

    @staticmethod
    def _channels_first(x: Tensor) -> Tensor:
        return x.permute(0, 1, 4, 2, 3).contiguous()

    def _check_features(self, features: Tensor) -> None:
        expected = (self.feature_dim, self.spatial_size, self.spatial_size)
        if features.ndim != 5 or tuple(features.shape[2:]) != expected:
            raise ValueError(f"Expected features [B,T,{expected[0]},{expected[1]},{expected[2]}], got {tuple(features.shape)}")
        if features.shape[1] < 2:
            raise ValueError("ACT-LAM requires at least two frames")

    # -------------------------------------------------------- inverse dynamics
    def get_latent_actions(self, features: Tensor) -> Tensor:
        """z_{1:T-1} for a clip of T frames."""

        self._check_features(features)
        s = self.dynamics_adapter(self._channels_last(features))
        return self.idm(s[:, 1:] - s[:, :-1])

    def get_action_to_patch_attention(self, features: Tensor) -> Tensor:
        """A_t of every action query, [B,T-1,M,H,W] (paper Fig. 5)."""

        self._check_features(features)
        s = self.dynamics_adapter(self._channels_last(features))
        _, attention = self.idm(s[:, 1:] - s[:, :-1], return_attention=True)
        return attention

    # --------------------------------------------------------- teacher forcing
    def _teacher_forcing(self, features: Tensor) -> dict[str, Tensor]:
        self._check_features(features)
        f = self._channels_last(features)
        s = self.dynamics_adapter(f)
        s_t = s[:, :-1]
        delta_s = s[:, 1:] - s_t
        z = self.idm(delta_s)
        delta_s_hat = self.fdm(s_t, z)
        s_hat_next = s_t + delta_s_hat
        f_hat_next = self.decoder(s_hat_next, f[:, :1])
        return {
            "f_next": f[:, 1:],
            "delta_s": delta_s,
            "z": z,
            "delta_s_hat": delta_s_hat,
            "f_hat_next": f_hat_next,
        }

    def compute_losses(self, out: Mapping[str, Tensor]) -> dict[str, Tensor]:
        z = out["z"]
        z_hat = self.idm(out["delta_s_hat"])  # I_phi(s^_{t+1} - s_t)
        z_bwd = self.idm(-out["delta_s"])  # I_phi(s_t - s_{t+1})
        return {
            "rec": reconstruction_loss(out["f_hat_next"], out["f_next"]),
            "grid": grid_loss(out["delta_s_hat"], out["delta_s"]),
            "act": action_consistency_loss(z, z_hat),
            "l2": action_norm_loss(z),
            "sym": symmetry_loss(z, z_bwd),
            "var": variance_loss(z),
        }

    def training_step(self, features: Tensor, *, context: Mapping[str, object], stage: str) -> TrainingOutput:
        del context
        if canonical_training_stage(stage) != "teacher_forcing":
            raise ValueError(f"ACT-LAM is trained with teacher forcing only, got stage {stage!r}")
        out = self._teacher_forcing(features)
        losses = self.compute_losses(out)
        total = losses["rec"].new_zeros(())
        for key, value in losses.items():
            total = total + self.loss_weights[key] * value
        return TrainingOutput(
            loss=total,
            losses=losses,
            predictions={
                "latent_actions": out["z"],
                "reconstructed_states": self._channels_first(out["f_hat_next"]),
            },
        )

    def validation_step(self, features: Tensor, *, context: Mapping[str, object], stage: str) -> TrainingOutput:
        return self.training_step(features, context=context, stage=stage)

    # ---------------------------------------------------- autoregressive rollout
    def rollout_from_context(
        self, initial_features: Tensor, latent_actions: Tensor, context_states: Tensor | None = None
    ) -> RolloutOutput:
        """Roll out f^_{1:K} from f_0 [B,768,H,W] and z_{0:K-1} [B,K,256].

        Only f_0, the latent actions, and the generated state prefix are read.
        The returned ``rollout_states`` holds f_0 followed by the K predictions.
        """

        expected = (self.feature_dim, self.spatial_size, self.spatial_size)
        if initial_features.ndim != 4 or tuple(initial_features.shape[1:]) != expected:
            raise ValueError(f"initial_features must have shape [B,{expected[0]},{expected[1]},{expected[2]}]")
        if latent_actions.ndim != 3 or latent_actions.shape[0] != initial_features.shape[0]:
            raise ValueError("latent_actions must have shape [B,K,d_z]")
        if latent_actions.shape[2] != self.action_dim:
            raise ValueError(f"Expected d_z={self.action_dim}, got {latent_actions.shape[2]}")
        if context_states is not None:
            raise ValueError("ACT-LAM conditions only on f_0; context_states must be None")
        f0 = self._channels_last(initial_features[:, None])
        s_prefix = [self.dynamics_adapter(f0)]
        z_prefix: list[Tensor] = []
        generated = [initial_features]
        for k in range(latent_actions.shape[1]):
            z_prefix.append(latent_actions[:, k : k + 1])
            delta_s_hat = self.fdm.predict_last(torch.cat(s_prefix, dim=1), torch.cat(z_prefix, dim=1))
            s_hat = s_prefix[-1] + delta_s_hat
            s_prefix.append(s_hat)
            generated.append(self._channels_first(self.decoder(s_hat, f0))[:, 0])
        rollout_states = torch.stack(generated, dim=1)
        s_hat_all = torch.cat(s_prefix[1:], dim=1) if len(s_prefix) > 1 else s_prefix[0][:, :0]
        return RolloutOutput(
            rollout_states=rollout_states,
            latent_actions=latent_actions,
            rollout_deltas=rollout_states[:, 1:] - rollout_states[:, :-1],
            metrics={"s_hat": s_hat_all},
        )

    def rollout(self, features: Tensor, latent_actions: Tensor | None = None) -> RolloutOutput:
        self._check_features(features)
        if latent_actions is None:
            latent_actions = self.get_latent_actions(features)
        return self.rollout_from_context(features[:, 0], latent_actions)


__all__ = ["ACTLAM", "DEFAULT_LOSS_WEIGHTS"]
