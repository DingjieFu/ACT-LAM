"""Validation-time RGB visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator

from act_lam.models.representation import VisualRepresentation

def reconstruction_grid(
    predicted_images: torch.Tensor, target_images: torch.Tensor
) -> torch.Tensor:
    """Build a [target row; prediction row] image grid on the CPU."""

    if predicted_images.ndim != 4 or target_images.ndim != 4:
        raise ValueError("Decoded images must have shape [N,3,H,W]")
    if predicted_images.shape != target_images.shape:
        raise ValueError(
            "Predicted and target image batches must have the same shape, got "
            f"{tuple(predicted_images.shape)} and {tuple(target_images.shape)}"
        )
    if predicted_images.shape[1] != 3:
        raise ValueError("Decoded images must have three RGB channels")
    from torchvision.utils import make_grid

    sample_count = predicted_images.shape[0]
    rows = torch.cat((target_images, predicted_images), dim=0)
    return make_grid(rows.float().clamp(0.0, 1.0), nrow=sample_count, padding=2)


def make_reconstruction_grid(
    predicted_images: torch.Tensor,
    target_images: torch.Tensor,
    path: str | Path,
) -> Path:
    """Save an interleaved prediction/target RGB grid and return its path."""

    from torchvision.utils import save_image

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(reconstruction_grid(predicted_images, target_images), str(output_path))
    return output_path


@torch.no_grad()
def save_validation_visualization(
    representation: VisualRepresentation,
    visual_pair: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    device: torch.device,
    accelerator: Accelerator,
    output_dir: Path,
    step: int,
    max_samples: int,
    save_local: bool,
    log_wandb: bool,
    wandb_run: Any,
) -> Path | None:
    """Decode validation states and optionally save/log a reconstruction grid."""

    if visual_pair is None or max_samples <= 0 or not (save_local or log_wandb):
        return None
    predicted_states, target_states = visual_pair
    visual_count = min(max_samples + 1, predicted_states.shape[0])
    predicted_states = predicted_states[:visual_count].to(device, non_blocking=True)
    target_states = target_states[:visual_count].to(device, non_blocking=True)
    with accelerator.autocast():
        predicted_images = representation.decode_video(predicted_states)
        target_images = representation.decode_video(target_states)
    grid = reconstruction_grid(
        predicted_images.float().cpu(), target_images.float().cpu()
    )

    output_path: Path | None = None
    if save_local:
        from torchvision.utils import save_image

        output_path = output_dir / "visualizations" / f"reconstruction_step_{step}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(grid, str(output_path))
    if log_wandb and wandb_run is not None:
        import wandb

        wandb_run.log(
            {
                "validation/reconstruction": wandb.Image(
                    grid.permute(1, 2, 0).numpy(),
                    caption=f"target (top) / reconstruction (bottom) at step {step}",
                )
            },
            step=step,
        )
    return output_path
