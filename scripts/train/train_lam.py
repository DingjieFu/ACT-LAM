"""Hydra entry point for all LAM training objectives."""

import os
from pathlib import Path
import sys

# Must be set before CUDA/cuBLAS is initialized. The experiment seed itself is
# read from configs/base.yaml by the training engine.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hydra
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.training.entrypoint import execute


@hydra.main(
    config_path="../../configs",
    config_name="train/teacher_forcing",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    execute(cfg)


if __name__ == "__main__":
    main()
