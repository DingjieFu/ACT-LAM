"""Hydra entry point for registered LAM training stages."""

from __future__ import annotations

import json
import os
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from .engine import _configure_run_logger, run


def execute(cfg: DictConfig) -> None:
    """Run one composed Hydra configuration with cleanup and failure logging."""

    try:
        run(cfg)
    except Exception as exc:
        try:
            output_dir = Path(HydraConfig.get().runtime.output_dir)
            rank = int(os.environ.get("RANK", "0"))
            logger = _configure_run_logger(output_dir, rank)
            if rank == 0:
                logger.exception(
                    json.dumps(
                        {
                            "event": "run_failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        sort_keys=True,
                    )
                )
        except Exception:
            pass
        raise
