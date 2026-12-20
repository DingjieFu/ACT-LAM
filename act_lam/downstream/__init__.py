"""Downstream tasks built on the existing ACT-LAM model and representation APIs."""

from .adapters import ActionMLP, ActionToLatentAdapter, build_action_adapter
from .adapter_training import fit_action_adapter, load_adapter_checkpoint
from .datasets import LazyTrajectory, Trajectory, load_lazy_trajectories, load_trajectories
from .feature_extractor import (
    EncodedActionWindow,
    WindowRef,
    build_window_refs,
    extract_action_windows,
    load_window_batch,
    windows_to_pairs,
)
from .linear_probe import LinearActionProbe, run_linear_probe
from .runtime import DownstreamRuntime, load_downstream_runtime
from .visual_planning import run_visual_planning
from .vp2 import download_vp2

__all__ = [
    "ActionMLP",
    "ActionToLatentAdapter",
    "build_action_adapter",
    "fit_action_adapter",
    "EncodedActionWindow",
    "DownstreamRuntime",
    "LazyTrajectory",
    "LinearActionProbe",
    "Trajectory",
    "WindowRef",
    "build_window_refs",
    "extract_action_windows",
    "load_downstream_runtime",
    "load_adapter_checkpoint",
    "load_lazy_trajectories",
    "load_trajectories",
    "load_window_batch",
    "run_linear_probe",
    "run_visual_planning",
    "download_vp2",
    "windows_to_pairs",
]
