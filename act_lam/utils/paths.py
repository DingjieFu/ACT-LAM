"""Resolve ACT-LAM's shared external path configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"


@lru_cache(maxsize=1)
def load_paths_config() -> DictConfig:
    """Load and resolve the shared path config once per process."""

    config = OmegaConf.load(PATHS_CONFIG)
    if "paths" not in config:
        raise ValueError(f"Path config must define a paths mapping: {PATHS_CONFIG}")
    OmegaConf.resolve(config)
    return config


def get_path(name: str) -> Path:
    """Return one configured path by name."""

    value = OmegaConf.select(load_paths_config(), f"paths.{name}")
    if not isinstance(value, str) or not value.strip():
        if value is None:
            raise KeyError(f"Unknown ACT-LAM path: {name}")
        raise ValueError(f"Configured ACT-LAM path {name!r} cannot be empty")
    return Path(value).expanduser()


def data_root() -> Path:
    return get_path("data_root")


def model_root() -> Path:
    return get_path("model_root")


def experiment_root() -> Path:
    return get_path("experiment_root")


def tools_root() -> Path:
    return get_path("tools_root")


__all__ = [
    "PATHS_CONFIG",
    "PROJECT_ROOT",
    "data_root",
    "experiment_root",
    "get_path",
    "load_paths_config",
    "model_root",
    "tools_root",
]
