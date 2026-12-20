"""Generic validation driven by each LAM's training_step/validation_step."""

from __future__ import annotations

from typing import Any

import torch
from accelerate import Accelerator

from act_lam.models.interface import TrainingOutput
from act_lam.models.representation import VisualRepresentation

def _context(batch: dict[str, Any], global_step: int | None = None) -> dict[str, Any]:
    context = {
        key: batch[key]
        for key in ("actions", "action_mask", "metadata", "dataset_indices")
        if key in batch
    }
    if global_step is not None:
        context["global_step"] = int(global_step)
    return context


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    representation: VisualRepresentation,
    loader: Any,
    device: torch.device,
    precision: str,
    max_batches: int | None,
    *,
    stage: str,
    collect_visuals: bool = False,
    max_visual_samples: int = 0,
    accelerator: Accelerator,
    global_step: int | None = None,
) -> dict[str, float] | tuple[dict[str, float], object | None]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    visual_payload: object | None = None
    for batch in loader:
        observations = batch["observations"].to(device, non_blocking=True)
        with accelerator.autocast():
            states = representation.encode_video(observations)
            method = getattr(model, "validation_step", model.training_step)
            output = method(
                states,
                context=_context(batch, global_step=global_step),
                stage=stage,
            )
        if not isinstance(output, TrainingOutput):
            raise TypeError(
                f"{type(model).__name__} validation_step must return TrainingOutput"
            )
        values = {"loss": output.loss, **output.losses}
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        if collect_visuals and visual_payload is None and max_visual_samples > 0:
            predictions = output.predictions
            if "reconstructed_states" in predictions:
                predicted = torch.cat(
                    (states[:, :1], predictions["reconstructed_states"]), dim=1
                ).flatten(0, 1)
                target = states.flatten(0, 1)
                sample_count = min(max_visual_samples + 1, predicted.shape[0])
                visual_payload = (
                    predicted[:sample_count].detach().float().cpu(),
                    target[:sample_count].detach().float().cpu(),
                )
        count += 1
        if max_batches is not None and max_batches > 0 and count >= max_batches:
            break
    model.train()
    if count == 0:
        raise RuntimeError("Validation loader produced no batches")
    names = sorted(totals)
    reduced = torch.tensor(
        [totals[name] for name in names] + [count], device=device, dtype=torch.float64
    )
    reduced = accelerator.reduce(reduced, reduction="sum")
    total_count = float(reduced[-1])
    metrics = {
        name: float(reduced[index]) / total_count
        for index, name in enumerate(names)
    }
    return (metrics, visual_payload) if collect_visuals else metrics
