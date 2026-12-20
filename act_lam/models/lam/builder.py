"""Build ACT-LAM from ``configs/model/act_lam.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .aq_idm import ActionQueryIDM
from .at_fdm import ActionTokenFDM
from .dynamics_adapter import DynamicsAdapter
from .fusion_decoder import FusionDecoder
from .model import ACTLAM


def _section(params: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = params.get(name) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"model.params.{name} must be a mapping")
    return value


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_lam(config: Mapping[str, Any], representation: Any, device: torch.device) -> ACTLAM:
    name = str(config.get("name", "")).strip().lower()
    if name != ACTLAM.model_name:
        raise ValueError(f"model.name must be {ACTLAM.model_name!r}, got {name!r}")
    params = config.get("params") or {}
    feature_dim = int(params.get("feature_dim", 768))
    spatial_size = int(params.get("spatial_size", 16))
    state_dim = int(params.get("state_dim", 128))
    action_dim = int(params.get("action_dim", 256))
    if int(representation.state_channels) != feature_dim:
        raise ValueError(f"feature_dim={feature_dim} must match representation.state_channels={representation.state_channels}")
    expected_shape = (feature_dim, spatial_size, spatial_size)
    if representation.state_shape is not None and tuple(representation.state_shape) != expected_shape:
        raise ValueError(f"ACT-LAM expects feature shape {expected_shape}, got {tuple(representation.state_shape)}")

    adapter_cfg = _section(params, "dynamics_adapter")
    idm_cfg = _section(params, "idm")
    fdm_cfg = _section(params, "fdm")
    decoder_cfg = _section(params, "decoder")

    # Construction order (IDM, FDM, adapter, decoder) fixes the random
    # initialization for a given seed; keep it unchanged.
    idm = ActionQueryIDM(
        state_dim=state_dim,
        hidden_dim=int(idm_cfg.get("hidden_dim", 384)),
        action_dim=action_dim,
        num_queries=int(idm_cfg.get("num_queries", 8)),
        num_heads=int(idm_cfg.get("num_heads", 8)),
        transition_depth=int(idm_cfg.get("transition_depth", 3)),
        query_mixer_layers=int(idm_cfg.get("query_mixer_layers", 2)),
        temporal_mixer_layers=int(idm_cfg.get("temporal_mixer_layers", 2)),
        temporal_context_radius=int(idm_cfg.get("temporal_context_radius", 1)),
        spatial_size=spatial_size,
        dropout=float(idm_cfg.get("dropout", 0.1)),
    )
    fdm = ActionTokenFDM(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=int(fdm_cfg.get("hidden_dim", 384)),
        depth=int(fdm_cfg.get("depth", 4)),
        num_heads=int(fdm_cfg.get("num_heads", 8)),
        head_dim=int(fdm_cfg.get("head_dim", 48)),
        dropout=float(fdm_cfg.get("dropout", 0.1)),
        attention_dropout=float(fdm_cfg.get("attention_dropout", 0.1)),
        ffn_multiplier=int(fdm_cfg.get("ffn_multiplier", 4)),
        spatial_size=spatial_size,
        max_sequence_length=int(fdm_cfg.get("max_sequence_length", 64)),
        gate_init=float(fdm_cfg.get("gate_init", -1.0)),
    )
    dynamics_adapter = DynamicsAdapter(
        feature_dim=feature_dim,
        hidden_dim=int(adapter_cfg.get("hidden_dim", 384)),
        state_dim=state_dim,
        depth=int(adapter_cfg.get("depth", 3)),
    )
    decoder = FusionDecoder(
        state_dim=state_dim,
        feature_dim=feature_dim,
        hidden_dim=int(decoder_cfg.get("hidden_dim", feature_dim)),
        structure_depth=int(decoder_cfg.get("structure_depth", 2)),
        fusion_layers=int(decoder_cfg.get("fusion_layers", 2)),
        num_heads=int(decoder_cfg.get("num_heads", 8)),
        dropout=float(decoder_cfg.get("dropout", 0.1)),
    )
    model = ACTLAM(
        dynamics_adapter=dynamics_adapter,
        idm=idm,
        fdm=fdm,
        decoder=decoder,
        feature_dim=feature_dim,
        spatial_size=spatial_size,
        state_dim=state_dim,
        action_dim=action_dim,
        loss_weights=params.get("loss_weights"),
    ).to(device)
    model.apply(_init_weights)
    return model


__all__ = ["build_lam"]
