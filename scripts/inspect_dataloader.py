"""Load one training and validation batch and print their shapes and metadata."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.data.build import build_dataloaders
from act_lam.utils.paths import load_paths_config


def batch_summary(batch: dict[str, Any]) -> dict[str, Any]:
    tensor: torch.Tensor = batch["observations"]
    return {
        "input_kind": batch["input_kind"],
        "tensor_key": "observations",
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "video_ids": batch["video_ids"],
        "frame_indices": batch["frame_indices"].tolist(),
        "dataset_indices": batch["dataset_indices"].tolist(),
    }


@hydra.main(
    config_path="../configs/data", config_name="mixed", version_base=None
)
def main(data_cfg: DictConfig) -> None:
    # The loader API expects the data group under cfg.data, while this diagnostic
    # entry point intentionally loads the data group directly.
    cfg = OmegaConf.merge(load_paths_config(), {"data": data_cfg})
    OmegaConf.resolve(cfg)
    loaders = build_dataloaders(cfg)
    payload = {
        "train": batch_summary(next(iter(loaders.train))),
        "validation": batch_summary(next(iter(loaders.val))),
    }
    print(OmegaConf.to_yaml(OmegaConf.create(payload)))


if __name__ == "__main__":
    main()
