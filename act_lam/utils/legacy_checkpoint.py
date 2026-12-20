"""Convert checkpoints written by the earlier TAP-0729 code (model name ``compact``).

The tensors are unchanged. Only parameter names, the model config schema and
module paths stored in the checkpoint are rewritten to the ACT-LAM names.
Parameter order is identical, so optimizer states stay valid.
"""

from __future__ import annotations

import copy
import re
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch


LEGACY_MODEL_NAME = "compact"

_PREFIX_RULES = (
    ("state_adapter.", "dynamics_adapter."),
    ("inverse_model.stem.", "idm.transition_encoder.stem."),
    ("inverse_model.local_blocks.", "idm.transition_encoder.blocks."),
    ("inverse_model.spatial_pos", "idm.spatial_pos"),
    ("inverse_model.queries", "idm.action_queries"),
    ("inverse_model.attention_query.", "idm.w_q."),
    ("inverse_model.attention_key.", "idm.w_k."),
    ("inverse_model.value_proj.", "idm.w_v."),
    ("inverse_model.query_mixer.", "idm.query_mixer."),
    ("inverse_model.temporal_mixer.", "idm.temporal_mixer."),
    ("inverse_model.query_action.", "idm.f_query."),
    ("inverse_model.query_gate.", "idm.g."),
    ("inverse_model.action_head.", "idm.f_action."),
    ("forward_dynamics.state_proj.", "fdm.state_embed."),
    ("forward_dynamics.action_proj.", "fdm.f_proj."),
    ("forward_dynamics.spatial_pos", "fdm.spatial_pos"),
    ("forward_dynamics.temporal_pos", "fdm.temporal_pos"),
    ("forward_dynamics.to_delta.", "fdm.to_delta_s."),
    ("decoder.structure_decoder.", "decoder.structure_decoder."),
    ("decoder.spatial_pos", "decoder.spatial_pos"),
    ("decoder.output.", "decoder.output_proj."),
)

_FDM_BLOCK_RULES = {
    "spatial_norm": "norm_sa",
    "spatial_attention": "self_attention",
    "temporal_norm": "norm_temporal",
    "temporal_attention": "temporal_attention",
    "action_norm": "norm_h",
    "action_modulation": "h",
    "action_gate": "g",
    "patch_norm": "norm_s",
    "patch_ffn": "ffn_s",
    "action_ffn_norm": "norm_a",
    "action_ffn": "ffn_a",
}

_FUSION_BLOCK_RULES = {
    "norm_self": "norm_self",
    "self_attention": "self_attention",
    "norm_query": "norm_query",
    "norm_reference": "norm_anchor",
    "cross_attention": "cross_attention",
    "context_gate": "anchor_gate",
    "norm_ffn": "norm_ffn",
    "ffn": "ffn",
}

_FDM_BLOCK = re.compile(r"^forward_dynamics\.blocks\.(\d+)\.([a-z_]+)(.*)$")
_FUSION_BLOCK = re.compile(r"^decoder\.fusion\.(\d+)\.([a-z_]+)(.*)$")

_LOSS_NAMES = {
    "sensory_gen": "rec",
    "grid": "grid",
    "action": "act",
    "l2": "l2",
    "symmetry": "sym",
    "action_variance": "var",
}


def convert_key(key: str) -> str | None:
    """New parameter name, or None for the legacy metadata buffers."""

    if key == "_architecture_version" or key.startswith("_meta_"):
        return None
    match = _FDM_BLOCK.match(key)
    if match:
        index, name, rest = match.groups()
        return f"fdm.blocks.{index}.{_FDM_BLOCK_RULES[name]}{rest}"
    match = _FUSION_BLOCK.match(key)
    if match:
        index, name, rest = match.groups()
        return f"decoder.fusion_blocks.{index}.{_FUSION_BLOCK_RULES[name]}{rest}"
    for old, new in _PREFIX_RULES:
        if key.startswith(old):
            return new + key[len(old):]
    raise KeyError(f"Unknown legacy parameter name: {key}")


def convert_state_dict(state: Mapping[str, torch.Tensor]) -> "OrderedDict[str, torch.Tensor]":
    converted: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state.items():
        new_key = convert_key(key)
        if new_key is not None:
            converted[new_key] = value
    return converted


def convert_model_config(model_config: Mapping[str, Any]) -> dict[str, Any]:
    name = str(model_config.get("name", ""))
    if name != LEGACY_MODEL_NAME:
        raise ValueError(f"Only legacy model {LEGACY_MODEL_NAME!r} maps to ACT-LAM, got {name!r}")
    params = model_config.get("params", {})
    adapter = params.get("state_adapter", {})
    idm = params.get("idm", {})
    fdm = params.get("fdm", {})
    decoder = params.get("decoder", {})
    weights = params.get("loss_weights", {})
    return {
        "name": "act_lam",
        "params": {
            "feature_dim": int(params.get("embedding_dim", 768)),
            "spatial_size": int(params.get("spatial_size", 16)),
            "state_dim": int(params.get("structure_dim", 128)),
            "action_dim": int(params.get("action_dim", 256)),
            "dynamics_adapter": {
                "hidden_dim": int(adapter.get("hidden_dim", 384)),
                "depth": int(adapter.get("depth", 3)),
            },
            "idm": {
                "hidden_dim": int(idm.get("hidden_dim", 384)),
                "num_queries": int(idm.get("num_queries", 8)),
                "num_heads": int(idm.get("num_heads", 8)),
                "transition_depth": int(idm.get("local_conv_depth", 3)),
                "query_mixer_layers": int(idm.get("query_mixer_layers", 2)),
                "temporal_mixer_layers": int(idm.get("temporal_mixer_layers", 2)),
                "temporal_context_radius": int(idm.get("temporal_context_radius", 1)),
                "dropout": float(idm.get("dropout", 0.1)),
            },
            "fdm": {
                "hidden_dim": int(fdm.get("hidden_dim", 384)),
                "depth": int(fdm.get("depth", 4)),
                "num_heads": int(fdm.get("num_heads", 8)),
                "head_dim": int(fdm.get("dim_head", 48)),
                "ffn_multiplier": int(fdm.get("ffn_multiplier", 4)),
                "dropout": float(fdm.get("dropout", 0.1)),
                "attention_dropout": float(fdm.get("attention_dropout", 0.1)),
                "gate_init": float(fdm.get("action_gate_init", -1.0)),
                "max_sequence_length": int(fdm.get("max_sequence_length", 64)),
            },
            "decoder": {
                "hidden_dim": int(decoder.get("hidden_dim", 768)),
                "structure_depth": int(decoder.get("structure_depth", 2)),
                "fusion_layers": int(decoder.get("fusion_layers", 2)),
                "num_heads": int(decoder.get("num_heads", 8)),
                "dropout": float(decoder.get("dropout", 0.1)),
            },
            "loss_weights": {_LOSS_NAMES[key]: float(value) for key, value in weights.items()},
        },
    }


def _rewrite_strings(value: Any) -> Any:
    if isinstance(value, str):
        if value.startswith("tap."):
            return "act_lam." + value[len("tap."):]
        return value.replace("configs/models/decoders/ViTXL", "configs/decoder/ViTXL")
    if isinstance(value, Mapping):
        return {key: _rewrite_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_strings(item) for item in value]
    return value


def _convert_model_block(block: Mapping[str, Any], model_config: dict[str, Any]) -> dict[str, Any]:
    capabilities = [name for name in block.get("capabilities", []) if name in {"latent_action", "rollout"}]
    return {"name": "act_lam", "config": copy.deepcopy(model_config), "capabilities": capabilities}


def convert_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a pretraining, adapted LAM, or ActionMLP warm-up checkpoint."""

    result = dict(payload)
    if payload.get("format") == "tap_action_adapter":
        result["format"] = "act_lam_action_adapter"
        source = payload.get("source_model")
        if isinstance(source, Mapping):
            model_config = convert_model_config(source["config"])
            result["source_model"] = _convert_model_block(source, model_config)
        return result
    if "model_state" not in payload or "model" not in payload:
        raise ValueError("Not a TAP-0729 LAM checkpoint: missing model_state or model")
    model_config = convert_model_config(payload["model"]["config"])
    result["model"] = _convert_model_block(payload["model"], model_config)
    result["model_state"] = convert_state_dict(payload["model_state"])
    config = payload.get("config")
    if isinstance(config, Mapping):
        config = _rewrite_strings(dict(config))
        config["model"] = copy.deepcopy(model_config)
        result["config"] = config
    stage = payload.get("stage")
    if isinstance(stage, Mapping) and stage.get("name") == "rollout_finetune":
        raise ValueError("Rollout finetuned checkpoints are not part of ACT-LAM")
    return result


__all__ = ["convert_key", "convert_model_config", "convert_payload", "convert_state_dict"]
