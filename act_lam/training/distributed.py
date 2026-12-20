"""Distributed-training and numerical-runtime helpers for ACT-LAM."""

from __future__ import annotations

import math
import torch

from ..utils.reproducibility import configure_determinism


def accumulation_steps(
    global_batch_size: int, micro_batch_size: int, *, world_size: int = 1
) -> int:
    """Return the number of local micro-batches per optimizer update."""

    per_micro_step = micro_batch_size * world_size
    if global_batch_size <= 0 or per_micro_step <= 0:
        raise ValueError("Batch sizes must be positive")
    if global_batch_size % per_micro_step:
        raise ValueError(
            "global_batch_size must be divisible by data.batch_size * world_size"
        )
    return global_batch_size // per_micro_step


def lr_multiplier(step: int, *, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup followed by cosine decay."""

    if max_steps <= 0 or warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError("Require 0 <= warmup_steps < max_steps")
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps - 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

