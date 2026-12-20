"""Training objectives of ACT-LAM (paper Sec. 3.3, Eqs. 10 and 11).

    L_all = lambda_rec L_rec + lambda_grid L_grid + lambda_act L_act
          + lambda_l2 L_l2 + lambda_sym L_sym + lambda_var L_var

The weights live in configs/model/act_lam.yaml under ``loss_weights``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def reconstruction_loss(f_hat: Tensor, f: Tensor) -> Tensor:
    """L_rec: mean squared error between predicted and target DINOv2 features."""

    return F.mse_loss(f_hat, f)


def grid_loss(delta_s_hat: Tensor, delta_s: Tensor) -> Tensor:
    """L_grid: SmoothL1 between predicted and target state transitions."""

    return F.smooth_l1_loss(delta_s_hat, delta_s)


def action_consistency_loss(z: Tensor, z_hat: Tensor, collapse_std: float = 0.05) -> Tensor:
    """L_act: SmoothL1(I(Delta s^), stopgrad(I(Delta s))) plus an anti collapse hinge.

    The hinge adds 0.5 * max(0, collapse_std - mean_d Std(z_d)).
    """

    if z.shape != z_hat.shape:
        raise ValueError(f"Action tensors must have the same shape, got {z.shape} and {z_hat.shape}")
    mean_std = z.flatten(0, 1).std(dim=0, unbiased=False).mean()
    collapse_penalty = torch.relu(z.new_tensor(collapse_std) - mean_std)
    return F.smooth_l1_loss(z_hat, z.detach()) + 0.5 * collapse_penalty


def action_norm_loss(z: Tensor) -> Tensor:
    """L_l2: mean Euclidean norm of the latent actions."""

    return torch.linalg.vector_norm(z, dim=-1).mean()


def symmetry_loss(z_fwd: Tensor, z_bwd: Tensor) -> Tensor:
    """L_sym: mean of (cos(z_fwd, z_bwd) + 1)^2, with z_bwd = I(-Delta s)."""

    if z_fwd.shape != z_bwd.shape:
        raise ValueError("Forward and backward latent actions must have matching shapes")
    return (F.cosine_similarity(z_fwd, z_bwd, dim=-1) + 1.0).square().mean()


def variance_loss(z: Tensor, tau: float = 0.05) -> Tensor:
    """L_var: (1/d_z) sum_d max(0, tau - Std(z_d)), computed over batch and time."""

    if z.ndim != 3:
        raise ValueError("z must have shape [B,T,d_z]")
    std = z.flatten(0, 1).std(dim=0, unbiased=False)
    return torch.relu(z.new_tensor(float(tau)) - std).mean()


__all__ = [
    "action_consistency_loss",
    "action_norm_loss",
    "grid_loss",
    "reconstruction_loss",
    "symmetry_loss",
    "variance_loss",
]
