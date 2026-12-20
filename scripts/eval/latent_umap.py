"""Export a latent-action UMAP projection for a configured checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from act_lam.evaluation.latent_visualization import export_latent_umap


@hydra.main(
    config_path="../../configs",
    config_name="evaluation/latent_umap",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    output_dir = export_latent_umap(cfg)
    print(f"latent_umap_output={output_dir}")


if __name__ == "__main__":
    main()
