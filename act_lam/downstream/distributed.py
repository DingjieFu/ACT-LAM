"""Small Accelerate helpers shared by downstream training entry points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs


T = TypeVar("T")


def mixed_precision_name(precision: str) -> str:
    """Map ACT-LAM's precision names to Accelerate's names."""

    value = str(precision).lower()
    if value == "fp32":
        return "no"
    if value in {"bf16", "fp16"}:
        return value
    raise ValueError("precision must be one of: fp32, bf16, fp16")


def resolve_accumulation_steps(
    global_batch_size: int | None,
    local_batch_size: int,
    world_size: int,
    configured_steps: int | None = None,
) -> int:
    """Resolve and validate the optimizer accumulation factor.

    ``global_batch_size`` is optional so existing downstream configurations keep
    their one-micro-batch-per-update behavior. When it is provided, the value
    must be exactly represented by local batch, world size, and accumulation.
    """

    if local_batch_size <= 0 or world_size <= 0:
        raise ValueError("local_batch_size and world_size must be positive")
    if configured_steps is not None and configured_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if global_batch_size is None:
        return int(configured_steps or 1)
    if global_batch_size <= 0:
        raise ValueError("global_batch_size must be positive")
    micro_batch = local_batch_size * world_size
    if global_batch_size % micro_batch:
        raise ValueError(
            "global_batch_size must be divisible by "
            "batch_size * world_size: "
            f"{global_batch_size} % ({local_batch_size} * {world_size}) != 0"
        )
    resolved = global_batch_size // micro_batch
    if configured_steps is not None and configured_steps != resolved:
        raise ValueError(
            "gradient_accumulation_steps does not match global_batch_size: "
            f"configured {configured_steps}, expected {resolved}"
        )
    return int(resolved)


def make_accelerator(
    precision: str,
    device: str = "auto",
    gradient_accumulation_steps: int = 1,
) -> Accelerator:
    """Create the one accelerator used by a downstream process.

    ``run.py`` and the warm-up CLI both pass the requested precision here so
    the launcher and the runtime autocast context cannot silently disagree.
    """

    requested_device = str(device).lower()
    if requested_device.startswith("cuda:") and requested_device != "cuda":
        raise ValueError(
            "Multi-GPU downstream runs require runtime.device=auto or runtime.device=cuda"
        )
    cpu = requested_device == "cpu"
    if cpu and str(precision).lower() == "fp16":
        raise ValueError("fp16 downstream training requires CUDA")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    # The adaptation wrapper only exposes the trainable FDM and ActionMLP
    # paths. Traversing the full frozen LAM graph to discover unused
    # parameters adds a measurable cost to every backward pass. DiLA's
    # 3D-convolution weights include singleton dimensions, so forcing bucket
    # views would create stride-mismatch copies; leave that PyTorch default.
    return Accelerator(
        mixed_precision=mixed_precision_name(precision),
        cpu=cpu,
        gradient_accumulation_steps=int(gradient_accumulation_steps),
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=False,
                gradient_as_bucket_view=False,
            )
        ],
    )


def shard_items(items: Sequence[T], accelerator: Accelerator) -> list[T]:
    """Partition metadata/windows across ranks without copying RGB tensors."""

    values = list(items)
    if not values:
        return []
    if accelerator.num_processes == 1:
        return values
    shard = values[accelerator.process_index :: accelerator.num_processes]
    # A tiny smoke-test set can contain fewer items than GPUs. Reusing one
    # item keeps all ranks in the same collective sequence while preserving
    # the normal disjoint partition for real datasets.
    return shard or [values[accelerator.process_index % len(values)]]


def reduce_scalar(accelerator: Accelerator, value: float | torch.Tensor) -> float:
    """Average a scalar across ranks for a single logged metric."""

    tensor = value if isinstance(value, torch.Tensor) else torch.tensor(value)
    tensor = tensor.detach().to(accelerator.device, dtype=torch.float32)
    return float(accelerator.reduce(tensor, reduction="mean").item())


def broadcast_object(accelerator: Accelerator, value: T | None) -> T:
    """Broadcast a small Python value using PyTorch's stable collective API."""

    if accelerator.num_processes == 1:
        if value is None:
            raise ValueError("The single process must provide a broadcast value")
        return value
    objects: list[object | None] = [value if accelerator.is_main_process else None]
    torch.distributed.broadcast_object_list(objects, src=0)
    if objects[0] is None:
        raise RuntimeError("Distributed broadcast returned no object")
    return objects[0]  # type: ignore[return-value]


def grad_scaler(accelerator: Accelerator):
    """Return Accelerate's fp16 scaler, if the current precision uses one."""

    return getattr(accelerator, "scaler", None)


__all__ = [
    "broadcast_object",
    "grad_scaler",
    "make_accelerator",
    "mixed_precision_name",
    "resolve_accumulation_steps",
    "reduce_scalar",
    "shard_items",
]
