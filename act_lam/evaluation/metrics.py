"""Per-sample evaluation metrics with no cross-sample aggregation."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F


def state_mse_per_step(predicted: torch.Tensor, target: torch.Tensor) -> list[float]:
    """Return state MSE for each future step, excluding the initial state."""

    if predicted.shape != target.shape or predicted.ndim != 4:
        raise ValueError(
            "State metric inputs must have identical shape [T,C,H,W], got "
            f"{tuple(predicted.shape)} and {tuple(target.shape)}"
        )
    if predicted.shape[0] < 2:
        raise ValueError("State metrics require at least two states")
    values = (predicted[1:].float() - target[1:].float()).square().mean(dim=(1, 2, 3))
    return [float(value) for value in values]


class MetricAggregator:
    """Future aggregation hook; v1 intentionally keeps it unused."""

    def update(self, sample_metrics: dict[str, Any]) -> None:
        del sample_metrics

    def finalize(self) -> dict[str, Any]:
        return {}


class FrameMetricSuite:
    """Compute standard RGB metrics per frame without averaging samples."""

    def __init__(
        self,
        device: torch.device,
        metrics: Iterable[str] = ("rgb.psnr", "rgb.ssim", "rgb.lpips"),
        *,
        lpips_cache_dir: str | Path | None = None,
    ) -> None:
        self.device = device
        self.metrics = tuple(str(metric) for metric in metrics)
        self._ssim = None
        self._lpips = None
        self.ssim_error: str | None = None
        self.lpips_error: str | None = None
        if "rgb.ssim" in self.metrics:
            try:
                from torchmetrics.image import StructuralSimilarityIndexMeasure

                self._ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
                self._ssim.eval()
            except Exception as exc:  # pragma: no cover - depends on optional install
                self.ssim_error = f"SSIM unavailable: {type(exc).__name__}: {exc}"
                warnings.warn(self.ssim_error, RuntimeWarning, stacklevel=2)
        if "rgb.lpips" in self.metrics:
            try:
                if lpips_cache_dir is not None:
                    cache_path = Path(lpips_cache_dir).expanduser()
                    cache_path.mkdir(parents=True, exist_ok=True)
                    torch.hub.set_dir(str(cache_path))
                from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

                self._lpips = LearnedPerceptualImagePatchSimilarity(
                    net_type="alex", normalize=True
                ).to(device)
                self._lpips.eval()
            except Exception as exc:  # pragma: no cover - depends on optional install
                self.lpips_error = f"LPIPS unavailable: {type(exc).__name__}: {exc}"
                warnings.warn(self.lpips_error, RuntimeWarning, stacklevel=2)

    @staticmethod
    def _fallback_ssim(predicted: torch.Tensor, target: torch.Tensor) -> float:
        dims = (-1, -2)
        mean_pred = predicted.mean(dim=dims, keepdim=True)
        mean_target = target.mean(dim=dims, keepdim=True)
        var_pred = (predicted - mean_pred).square().mean(dim=dims, keepdim=True)
        var_target = (target - mean_target).square().mean(dim=dims, keepdim=True)
        covariance = (
            (predicted - mean_pred) * (target - mean_target)
        ).mean(dim=dims, keepdim=True)
        c1, c2 = 0.01**2, 0.03**2
        score = ((2 * mean_pred * mean_target + c1) * (2 * covariance + c2)) / (
            (mean_pred.square() + mean_target.square() + c1)
            * (var_pred + var_target + c2)
        )
        return float(score.mean())

    @torch.inference_mode()
    def compare(self, predicted: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
        if predicted.shape != target.shape or predicted.ndim != 4:
            raise ValueError(
                "RGB metric inputs must have identical shape [T,3,H,W], got "
                f"{tuple(predicted.shape)} and {tuple(target.shape)}"
            )
        if predicted.shape[1] != 3:
            raise ValueError("RGB metrics require three channels")
        predicted = predicted.float().clamp(0.0, 1.0)
        target = target.float().clamp(0.0, 1.0)
        values: dict[str, list[float | None]] = {}
        if "rgb.psnr" in self.metrics:
            psnr: list[float] = []
            for current, reference in zip(predicted, target, strict=True):
                mse = (current - reference).square().mean()
                psnr.append(
                    float("inf")
                    if float(mse) == 0.0
                    else float(10.0 * torch.log10(1.0 / mse))
                )
            values["rgb.psnr"] = psnr
        if "rgb.ssim" in self.metrics:
            ssim: list[float | None] = []
            for current, reference in zip(predicted, target, strict=True):
                current = current.unsqueeze(0)
                reference = reference.unsqueeze(0)
                if self._ssim is None:
                    ssim.append(None)
                elif min(current.shape[-2:]) < 11:
                    ssim.append(self._fallback_ssim(current, reference))
                else:
                    self._ssim.reset()
                    ssim.append(float(self._ssim(current.to(self.device), reference.to(self.device))))
            values["rgb.ssim"] = ssim
        if "rgb.lpips" in self.metrics:
            lpips: list[float | None] = []
            for current, reference in zip(predicted, target, strict=True):
                current = current.unsqueeze(0)
                reference = reference.unsqueeze(0)
                if self._lpips is None:
                    lpips.append(None)
                    continue
                if min(current.shape[-2:]) < 64:
                    current = F.interpolate(current, size=(64, 64), mode="bilinear", align_corners=False)
                    reference = F.interpolate(reference, size=(64, 64), mode="bilinear", align_corners=False)
                self._lpips.reset()
                lpips.append(float(self._lpips(current.to(self.device), reference.to(self.device))))
            values["rgb.lpips"] = lpips
        return {
            "per_frame": values,
            "metadata": {
                "data_range": 1.0,
                "ssim_window": 11,
                "ssim_sigma": 1.5,
                "lpips_network": "alex",
                "ssim_error": self.ssim_error,
                "lpips_error": self.lpips_error,
            },
        }


__all__ = ["FrameMetricSuite", "MetricAggregator", "state_mse_per_step"]
