import json
import math
from copy import copy

import torch
import torch.nn.functional as F


def resolve_low_resolution_filter_variance(
    reference_filter_variance: float,
    downsample_factor: float,
) -> float:
    """Scale a pixel-unit covariance filter variance to lower-resolution coordinates."""
    if reference_filter_variance <= 0:
        raise ValueError("reference_filter_variance must be positive")
    if downsample_factor <= 1:
        raise ValueError("downsample_factor must be greater than 1")
    return reference_filter_variance / (downsample_factor * downsample_factor)


def calculate_psnr(prediction: torch.Tensor, reference: torch.Tensor) -> float:
    """Calculate PSNR in dB for images in [0, 1]."""
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference must have the same shape")
    mse = torch.mean((prediction.float() - reference.float()) ** 2).item()
    if mse == 0:
        return math.inf
    return -10.0 * math.log10(mse)


def super_resolve(
    image: torch.Tensor,
    size: tuple[int, int],
    mode: str = "bilinear",
) -> torch.Tensor:
    """Upsample a [C, H, W] image with one fixed super-resolution operator."""
    if image.ndim != 3:
        raise ValueError("image must have shape [C, H, W]")
    if mode not in {"nearest", "bilinear", "bicubic"}:
        raise ValueError("mode must be nearest, bilinear, or bicubic")
    align_corners = None if mode == "nearest" else False
    return F.interpolate(
        image.unsqueeze(0),
        size=size,
        mode=mode,
        align_corners=align_corners,
    ).squeeze(0)


def summarize_gaussian_stats(
    reference_radii: torch.Tensor,
    direct_radii: torch.Tensor,
    corrected_radii: torch.Tensor,
) -> dict:
    """Summarize discrete rasterizer coverage from per-Gaussian projected radii."""
    tensors = [reference_radii, direct_radii, corrected_radii]
    if any(tensor.ndim != 1 for tensor in tensors):
        raise ValueError("radii tensors must be one-dimensional")
    if len({tensor.numel() for tensor in tensors}) != 1:
        raise ValueError("radii tensors must have the same length")

    reference_mask = reference_radii > 0
    direct_mask = direct_radii > 0
    corrected_mask = corrected_radii > 0
    reference_contributing = int(reference_mask.sum().item())
    direct_contributing = int(direct_mask.sum().item())
    corrected_contributing = int(corrected_mask.sum().item())
    direct_loss = reference_mask & ~direct_mask
    corrected_loss = reference_mask & ~corrected_mask
    corrected_subpixel = corrected_mask & (corrected_radii <= 1)

    reference_radius_mean = _positive_mean(reference_radii)
    direct_radius_mean = _positive_mean(direct_radii)
    corrected_radius_mean = _positive_mean(corrected_radii)

    return {
        "total_gaussians": int(reference_radii.numel()),
        "reference_contributing": reference_contributing,
        "direct_contributing": direct_contributing,
        "corrected_contributing": corrected_contributing,
        "direct_coverage_loss_count": int(direct_loss.sum().item()),
        "corrected_coverage_loss_count": int(corrected_loss.sum().item()),
        "corrected_subpixel_count": int(corrected_subpixel.sum().item()),
        "reference_radius_mean": reference_radius_mean,
        "direct_radius_mean": direct_radius_mean,
        "corrected_radius_mean": corrected_radius_mean,
        "direct_radius_ratio": _safe_ratio(direct_radius_mean, reference_radius_mean),
        "corrected_radius_ratio": _safe_ratio(corrected_radius_mean, reference_radius_mean),
        "direct_coverage_loss_rate": _safe_rate(direct_loss.sum().item(), reference_contributing),
        "corrected_coverage_loss_rate": _safe_rate(corrected_loss.sum().item(), reference_contributing),
        "corrected_subpixel_rate": _safe_rate(corrected_subpixel.sum().item(), reference_contributing),
    }


def classify_result(gain_db: float, stats: dict) -> str:
    """Provide a coarse diagnostic for a corrected-render PSNR change."""
    if gain_db > 0:
        return "corrected_render_improves"
    corrected_loss_rate = stats["corrected_coverage_loss_rate"]
    direct_loss_rate = stats["direct_coverage_loss_rate"]
    if corrected_loss_rate > max(0.01, direct_loss_rate):
        return "possible_discrete_gaussian_loss"
    return "possible_covariance_correction_mismatch"


def make_camera_args(dataset, target_width: int, data_device: str = "cpu"):
    """Create camera-loading arguments for an explicit target image width."""
    if target_width <= 0:
        raise ValueError("target_width must be positive")
    args = copy(dataset)
    args.resolution = int(target_width)
    args.data_device = data_device
    return args


def _positive_mean(radii: torch.Tensor) -> float:
    values = radii[radii > 0]
    if values.numel() == 0:
        return 0.0
    return float(values.float().mean().item())


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _safe_rate(numerator, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / denominator
