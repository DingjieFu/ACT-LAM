#!/usr/bin/env python3
"""Print the trainable parameters of each ACT-LAM component (paper Table 1).

    python scripts/tools/count_parameters.py [model.params.idm.num_queries=4 ...]
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.models.lam import build_lam


def main() -> None:
    config = OmegaConf.load(ROOT / "configs" / "model" / "act_lam.yaml")
    overrides = [item.removeprefix("model.") for item in sys.argv[1:]]
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    feature_dim = int(config.params.feature_dim)
    size = int(config.params.spatial_size)
    representation = SimpleNamespace(state_channels=feature_dim, state_shape=(feature_dim, size, size))
    model = build_lam(OmegaConf.to_container(config), representation, torch.device("cpu"))
    parts = {
        "Dynamics adapter": model.dynamics_adapter,
        "AQ-IDM": model.idm,
        "AT-FDM": model.fdm,
        "Fusion decoder": model.decoder,
    }
    total = 0
    for name, module in parts.items():
        count = sum(p.numel() for p in module.parameters() if p.requires_grad)
        total += count
        print(f"{name:<18}{count / 1e6:8.2f}M  ({count:,})")
    print(f"{'Total':<18}{total / 1e6:8.2f}M  ({total:,})")


if __name__ == "__main__":
    main()
