"""Run unified ACT-LAM qualitative or quantitative evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.evaluation.runner import run_evaluation


@hydra.main(
    config_path="../../configs",
    config_name="evaluation/quantitative",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    output_dir = run_evaluation(cfg)
    print(f"evaluation_output={output_dir}")


if __name__ == "__main__":
    main()
