#!/usr/bin/env python3
"""Per-Gaussian VRS rate selection and pixel-count benchmark for 3DGS."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

import sys

ROOT = Path(__file__).resolve().parent
for _sub in ("diff-gaussian-rasterization", "simple-knn"):
    sys.path.insert(0, str(ROOT / "submodules" / _sub))

from diff_gaussian_rasterization import _C
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import getProjectionMatrix
from utils.loss_utils import ssim
from utils.sh_utils import eval_sh

BLOCK_X = 16
BLOCK_Y = 16
ALPHA_THRESHOLD = 1.0 / 255.0
EARLY_STOP_T = 1.0e-4
POINT_CHUNK = 1024

RATE_NAMES = ("1x1", "1x2", "2x1", "2x2", "2x4", "4x2", "4x4")
RATE_TO_INDEX = {
    (1, 1): 0,
    (1, 2): 1,
    (2, 1): 2,
    (2, 2): 3,
    (2, 4): 4,
    (4, 2): 5,
    (4, 4): 6,
}
# M2 zone boundaries in squared Mahalanobis distance: center disk (d <= 0.5
# sigma), gradient ring (0.5 sigma < d <= 1.5 sigma), outer falloff/tail.
ZONE_D2 = (0.25, 2.25)
ZONE_COUNT = 3


@dataclass
class RasterizedView:
    golden: torch.Tensor
    radii: torch.Tensor
    means_2d: torch.Tensor
    conic_opacity: torch.Tensor
    depths: torch.Tensor
    ranges: torch.Tensor
    point_ids: torch.Tensor
    num_rendered: int


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=Path)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--num_views", type=int, default=1)
    parser.add_argument("--split", choices=("auto", "train", "test"), default="auto")
    parser.add_argument("--epsilon", nargs="+", type=float, default=(0.01,))
    parser.add_argument("--alpha_threshold", type=float, default=ALPHA_THRESHOLD)
    parser.add_argument("--vrs_alpha_limit", type=float, default=1.0)
    parser.add_argument("--min_psnr", type=float, default=40.0)
    parser.add_argument(
        "--rate_formula", choices=("gradient", "formula"), default="gradient",
        help="gradient uses measured max pixel change; formula uses axis/opacity/color formula.",
    )
    parser.add_argument(
        "--formula_mode", choices=("full", "axes"), default="full",
        help="full uses axes+opacity+color; axes uses only long/short axes.",
    )
    parser.add_argument(
        "--coarse_coverage", choices=("strict", "soft"), default="strict",
        help="strict zeroes coarse samples below alpha_threshold; soft keeps "
             "the raw anchor alpha (no second cutoff after reconstruction).",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_views", type=int, default=3)
    parser.add_argument("--single_gaussian", action="store_true")
    parser.add_argument("--single_size", type=int, default=128)
    parser.add_argument("--single_epsilon", type=float, default=0.01)
    parser.add_argument(
        "--scheme", choices=("uniform", "interior", "m2", "both", "all"), default="both",
        help="VRS scheme: uniform (one rate per Gaussian), interior (per-pixel, "
             "M3), m2 (Mahalanobis zones, M2), both (uniform+interior), all.",
    )
    return parser.parse_args()


def aligned_offset(base_pointer: int, offset: int, alignment: int = 128):
    pointer = base_pointer + offset
    return ((pointer + alignment - 1) & ~(alignment - 1)) - base_pointer


def typed_buffer_view(buffer, offset: int, count: int, dtype: torch.dtype):
    item_size = torch.empty((), dtype=dtype).element_size()
    return buffer.narrow(0, offset, count * item_size).view(dtype)


def parse_geometry_buffer(buffer: torch.Tensor, count: int):
    base = int(buffer.data_ptr())
    offset = 0
    offset = aligned_offset(base, offset)
    depths = typed_buffer_view(buffer, offset, count, torch.float32)
    offset += count * 4
    offset = aligned_offset(base, offset)
    offset += count * 3
    offset = aligned_offset(base, offset)
    radii = typed_buffer_view(buffer, offset, count, torch.int32)
    offset += count * 4
    offset = aligned_offset(base, offset)
    means_2d = typed_buffer_view(buffer, offset, count * 2, torch.float32).view(count, 2)
    offset += count * 2 * 4
    offset = aligned_offset(base, offset)
    offset += count * 6 * 4
    offset = aligned_offset(base, offset)
    conic_opacity = typed_buffer_view(buffer, offset, count * 4, torch.float32).view(count, 4)
    offset += count * 4 * 4
    offset = aligned_offset(base, offset)
    offset += count * 3 * 4
    offset = aligned_offset(base, offset)
    tiles_touched = typed_buffer_view(buffer, offset, count, torch.int32)
    return {
        "depths": depths,
        "radii": radii,
        "means_2d": means_2d,
        "conic_opacity": conic_opacity,
        "tiles_touched": tiles_touched,
    }


def parse_image_ranges(buffer: torch.Tensor, pixel_count: int, tile_count: int):
    base = int(buffer.data_ptr())
    offset = aligned_offset(base, 0)
    offset += pixel_count * 4
    offset = aligned_offset(base, offset)
    offset += pixel_count * 4
    offset = aligned_offset(base, offset)
    return typed_buffer_view(buffer, offset, tile_count * 2, torch.int32).view(tile_count, 2)


def parse_sorted_point_list(buffer: torch.Tensor, count: int):
    offset = aligned_offset(int(buffer.data_ptr()), 0)
    return typed_buffer_view(buffer, offset, count, torch.int32)


def parse_cfg(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text.startswith("Namespace(") or not text.endswith(")"):
        raise ValueError(f"Unsupported cfg_args format: {path}")
    expression = ast.parse(text, mode="eval").body
    if not isinstance(expression, ast.Call):
        raise ValueError(f"Unsupported cfg_args expression: {path}")
    return {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in expression.keywords
        if keyword.arg is not None
    }

def find_image(source_path: Path, image_dir: str, image_name: str):
    direct = source_path / image_dir / image_name
    if direct.exists():
        return direct
    stem = Path(image_name).stem.lower()
    matches = [path for path in (source_path / image_dir).iterdir() if path.stem.lower() == stem]
    if len(matches) != 1:
        raise FileNotFoundError(f"Cannot uniquely find {image_name} below {source_path / image_dir}")
    return matches[0]


def camera_tensors(camera, cfg, device):
    source_path = Path(cfg["source_path"])
    image_path = find_image(source_path, cfg["images"], camera["img_name"])
    with Image.open(image_path) as image:
        source_width, source_height = image.size

    resolution = cfg.get("resolution", -1)
    if resolution in (1, 2, 4, 8):
        width = round(source_width / resolution)
        height = round(source_height / resolution)
    elif resolution == -1:
        scale = max(1.0, source_width / 1600.0)
        width, height = int(source_width / scale), int(source_height / scale)
    else:
        scale = source_width / float(resolution)
        width, height = int(source_width / scale), int(source_height / scale)

    original_width = float(camera["width"])
    original_height = float(camera["height"])
    fov_x = 2.0 * math.atan(original_width / (2.0 * float(camera["fx"])))
    fov_y = 2.0 * math.atan(original_height / (2.0 * float(camera["fy"])))
    tan_fov_x = math.tan(0.5 * fov_x)
    tan_fov_y = math.tan(0.5 * fov_y)

    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, :3] = np.asarray(camera["rotation"], dtype=np.float32)
    camera_to_world[:3, 3] = np.asarray(camera["position"], dtype=np.float32)
    world_to_camera = np.linalg.inv(camera_to_world).astype(np.float32)

    view = torch.from_numpy(world_to_camera).transpose(0, 1).contiguous().to(device)
    projection = getProjectionMatrix(0.01, 100.0, fov_x, fov_y).transpose(0, 1).contiguous().to(device)
    full_projection = view @ projection
    camera_position = torch.tensor(camera["position"], dtype=torch.float32, device=device)
    return view, full_projection, camera_position, width, height, tan_fov_x, tan_fov_y


def load_gaussian_model(model_path: Path, iteration: int, device: torch.device):
    cfg = parse_cfg(model_path / "cfg_args")
    model = GaussianModel(cfg["sh_degree"])
    ply_path = model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    model.load_ply(ply_path, cfg.get("train_test_exp", False))
    return model


def view_colors(model, camera_position):
    direction = model.get_xyz - camera_position.repeat(model.get_xyz.shape[0], 1)
    direction = direction / direction.norm(dim=1, keepdim=True)
    sh_view = model.get_features.transpose(1, 2).view(
        -1, 3, (model.max_sh_degree + 1) ** 2
    )
    rgb = eval_sh(model.active_sh_degree, sh_view, direction)
    return torch.clamp_min(rgb + 0.5, 0.0).contiguous()


def rasterize_debug(
    means3d, colors, opacities, scales, rotations, view, projection,
    camera_position, width, height, tan_fov_x, tan_fov_y, background,
    device, antialiasing=False,
):
    empty = torch.empty((0,), dtype=torch.float32, device=device)
    result = _C.rasterize_gaussians(
        background, means3d, colors, opacities, scales, rotations, 1.0, empty,
        view, projection, float(tan_fov_x), float(tan_fov_y), height, width,
        empty, 0, camera_position, False, antialiasing, True,
    )
    num_rendered = int(result[0])
    if result[2].dtype == torch.int32 and result[2].numel() == means3d.shape[0]:
        _, golden, radii, geometry, binning, image, _ = result
    elif result[3].dtype == torch.int32 and result[3].numel() == means3d.shape[0]:
        _, golden, _, radii, geometry, binning, image = result
    else:
        raise RuntimeError("Unrecognized diff_gaussian_rasterization forward ABI")

    geometry_fields = parse_geometry_buffer(geometry, means3d.shape[0])
    grid_width = (width + BLOCK_X - 1) // BLOCK_X
    grid_height = (height + BLOCK_Y - 1) // BLOCK_Y
    ranges = parse_image_ranges(image, width * height, grid_width * grid_height)
    point_ids = parse_sorted_point_list(binning, num_rendered)
    if int((ranges[:, 1] - ranges[:, 0]).sum().item()) != num_rendered:
        raise RuntimeError("ImageState tile ranges do not match num_rendered")

    return RasterizedView(
        golden=golden,
        radii=geometry_fields["radii"],
        means_2d=geometry_fields["means_2d"],
        conic_opacity=geometry_fields["conic_opacity"],
        depths=geometry_fields["depths"],
        ranges=ranges,
        point_ids=point_ids,
        num_rendered=num_rendered,
    )

def alpha_for_points(point_ids, means_2d, conic_opacity, pixel_x, pixel_y):
    means = means_2d[point_ids]
    conic = conic_opacity[point_ids]
    dx = means[:, 0, None, None] - pixel_x[None, None, :]
    dy = means[:, 1, None, None] - pixel_y[None, :, None]
    power = (
        -0.5 * (
            conic[:, 0, None, None] * dx.square()
            + conic[:, 2, None, None] * dy.square()
        )
        - conic[:, 1, None, None] * dx * dy
    )
    alpha_raw = conic[:, 3, None, None] * torch.exp(power)
    return torch.clamp(alpha_raw, max=0.99)


def change_rate(change, epsilon):
    rate = torch.ones_like(change, dtype=torch.int64)
    rate[change <= epsilon / 4.0] = 4
    rate[(change > epsilon / 4.0) & (change <= epsilon / 2.0)] = 2
    return rate


def normalize_rate_pair(rate_x, rate_y):
    """Map unsupported 1x4/4x1 combinations to conservative supported rates."""
    if torch.is_tensor(rate_x):
        rate_y = torch.where((rate_x == 1) & (rate_y == 4), 2, rate_y)
        rate_x = torch.where((rate_x == 4) & (rate_y == 1), 2, rate_x)
        return rate_x, rate_y
    if rate_x == 1 and rate_y == 4:
        return 1, 2
    if rate_x == 4 and rate_y == 1:
        return 2, 1
    return rate_x, rate_y


def rate_index(rate_x, rate_y):
    rate_x, rate_y = normalize_rate_pair(rate_x, rate_y)
    key = rate_x * 10 + rate_y
    index = torch.zeros_like(key)
    index[key == 11] = 0
    index[key == 12] = 1
    index[key == 21] = 2
    index[key == 22] = 3
    index[key == 24] = 4
    index[key == 42] = 5
    index[key == 44] = 6
    return index


def rate_index_from_pair(rx, ry):
    rx, ry = normalize_rate_pair(rx, ry)
    return RATE_TO_INDEX[(rx, ry)]


def compute_tile_metrics(
    point_ids, tile_x, tile_y, width, height, means_2d, conic_opacity,
    colors, epsilon, alpha_threshold, full_count, rate_histogram, max_x, max_y,
    pixel_sample_count, max_alpha, zone_max_x, zone_max_y, zone_pixels,
    vrs_alpha_limit=1.0,
):
    if point_ids.numel() == 0:
        return

    offsets_x = torch.arange(-1, BLOCK_X + 1, device=point_ids.device)
    offsets_y = torch.arange(-1, BLOCK_Y + 1, device=point_ids.device)
    pixel_x = tile_x + offsets_x
    pixel_y = tile_y + offsets_y

    for start in range(0, point_ids.numel(), POINT_CHUNK):
        ids = point_ids[start : start + POINT_CHUNK].long()
        alpha_ext = alpha_for_points(ids, means_2d, conic_opacity, pixel_x, pixel_y)
        alpha = alpha_ext[:, 1 : BLOCK_X + 1, 1 : BLOCK_Y + 1]
        support = alpha >= alpha_threshold

        valid_pixel_x = (tile_x + torch.arange(BLOCK_X, device=ids.device))[None, None, :]
        valid_pixel_y = (tile_y + torch.arange(BLOCK_Y, device=ids.device))[None, :, None]
        valid_pixel = (valid_pixel_x < width) & (valid_pixel_y < height)
        support &= valid_pixel.expand_as(support)

        delta_right = (alpha_ext[:, 1 : BLOCK_X + 1, 2 : BLOCK_Y + 2] - alpha).abs()
        delta_left = (alpha - alpha_ext[:, 1 : BLOCK_X + 1, 0 : BLOCK_Y]).abs()
        # x-neighbour validity varies along the LAST axis (x)
        right_valid = (pixel_x[2 : BLOCK_X + 2] < width)[None, None, :]
        left_valid = (pixel_x[0 : BLOCK_X] >= 0)[None, None, :]
        delta_x = torch.where(
            right_valid.expand_as(delta_right), delta_right, torch.zeros_like(delta_right)
        )
        delta_x = torch.maximum(
            delta_x,
            torch.where(left_valid.expand_as(delta_left), delta_left, torch.zeros_like(delta_left)),
        )

        delta_down = (alpha_ext[:, 2 : BLOCK_X + 2, 1 : BLOCK_Y + 1] - alpha).abs()
        delta_up = (alpha - alpha_ext[:, 0 : BLOCK_X, 1 : BLOCK_Y + 1]).abs()
        # y-neighbour validity varies along the MIDDLE axis (y)
        down_valid = (pixel_y[2 : BLOCK_Y + 2] < height)[None, :, None]
        up_valid = (pixel_y[0 : BLOCK_Y] >= 0)[None, :, None]
        delta_y = torch.where(
            down_valid.expand_as(delta_down), delta_down, torch.zeros_like(delta_down)
        )
        delta_y = torch.maximum(
            delta_y,
            torch.where(up_valid.expand_as(delta_up), delta_up, torch.zeros_like(delta_up)),
        )

        # Worst-case contrast weight: a dark Gaussian contributes no direct
        # color, but its alpha gates the transmittance of everything behind
        # it, so black/white Gaussians must still sample finely. Bound the
        # visible change against ANY background in [0, 1]^3.
        color_sum = colors[ids].clamp(0.0, 1.0).sum(dim=1, keepdim=True)
        color_l1 = torch.maximum(color_sum, 3.0 - color_sum) / 3.0
        change_x = delta_x * color_l1[:, :, None]
        change_y = delta_y * color_l1[:, None, :]

        rate_x = change_rate(change_x, epsilon)
        rate_y = change_rate(change_y, epsilon)
        rate_x, rate_y = normalize_rate_pair(rate_x, rate_y)
        low_alpha = alpha <= vrs_alpha_limit
        rate_x = torch.where(low_alpha, rate_x, torch.ones_like(rate_x))
        rate_y = torch.where(low_alpha, rate_y, torch.ones_like(rate_y))

        # M3 per-pixel rates use the anchor-aware criterion so that the
        # counted samples match the reconstruction semantics.
        anchors_x = torch.round(means_2d[ids][:, 0]).long()
        anchors_y = torch.round(means_2d[ids][:, 1]).long()
        pixel_rx, pixel_ry = anchor_aware_rates(
            alpha, anchors_x, anchors_y, color_l1, epsilon
        )
        pixel_rx, pixel_ry = normalize_rate_pair(pixel_rx, pixel_ry)
        pixel_rx = torch.where(low_alpha, pixel_rx, torch.ones_like(pixel_rx))
        pixel_ry = torch.where(low_alpha, pixel_ry, torch.ones_like(pixel_ry))
        pixel_rate = rate_index(pixel_rx, pixel_ry)

        ids_flat = ids[:, None, None].expand_as(support)[support]
        values_x = change_x[support]
        values_y = change_y[support]
        rates_flat = pixel_rate[support]

        full_count.scatter_add_(0, ids_flat, torch.ones_like(ids_flat, dtype=full_count.dtype))
        hist_index = ids_flat * len(RATE_NAMES) + rates_flat
        rate_histogram.scatter_add_(
            0, hist_index, torch.ones_like(hist_index, dtype=rate_histogram.dtype)
        )
        max_x.scatter_reduce_(0, ids_flat, values_x, reduce="amax", include_self=True)
        max_y.scatter_reduce_(0, ids_flat, values_y, reduce="amax", include_self=True)

        pixel_weights = 1.0 / (pixel_rx[support].float() * pixel_ry[support].float())
        pixel_sample_count.scatter_add_(
            0, ids_flat, pixel_weights.to(dtype=pixel_sample_count.dtype)
        )
        max_alpha.scatter_reduce_(
            0, ids_flat, alpha[support], reduce="amax", include_self=True
        )

        # M2 zone statistics: per-zone max change and pixel count over the
        # Mahalanobis zones (center disk / gradient ring / outer falloff).
        tile_px = tile_x + torch.arange(BLOCK_X, device=ids.device)
        tile_py = tile_y + torch.arange(BLOCK_Y, device=ids.device)
        d2 = mahalanobis_d2(ids, means_2d, conic_opacity, tile_px, tile_py)
        zone = zone_index_from_d2(d2)
        zone_flat = (ids_flat * ZONE_COUNT + zone[support]).long()
        zone_max_x.scatter_reduce_(
            0, zone_flat, values_x, reduce="amax", include_self=True
        )
        zone_max_y.scatter_reduce_(
            0, zone_flat, values_y, reduce="amax", include_self=True
        )
        zone_pixels.scatter_add_(
            0, zone_flat, torch.ones_like(zone_flat, dtype=zone_pixels.dtype)
        )


def reconstruct_vrs_alpha(alpha, rate_x, rate_y):
    """Screen-aligned block mean + nearest replicate (doc 10.7 rule A)."""
    if rate_x == 1 and rate_y == 1:
        return alpha
    pooled = F.avg_pool2d(alpha.unsqueeze(1), kernel_size=(rate_y, rate_x))
    restored = pooled.repeat_interleave(rate_x, dim=-1).repeat_interleave(rate_y, dim=-2)
    return restored.squeeze(1)


def reconstruct_vrs_alpha_primitive(alpha, rate_x, rate_y, phase_x, phase_y):
    """Primitive-granularity VRS reconstruction (hardware FS-thread model).

    The coarse sample grid is anchored at each Gaussian's own projected
    center (phase), not at a screen-aligned block origin. Each coarse sample
    is a single alpha evaluation at the block's anchor pixel (its top-left
    pixel, clipped to the image), broadcast to every pixel of the block —
    matching hardware VRS where one fragment-shader invocation shades
    r_x * r_y pixels. alpha: [n, H, W], int rates/phases.
    """
    if rate_x == 1 and rate_y == 1:
        return alpha
    n, height, width = alpha.shape
    xs = torch.arange(width, device=alpha.device)
    block_x = (xs + phase_x) // rate_x
    anchor_x = (block_x * rate_x - phase_x).clamp(0, width - 1)
    ys = torch.arange(height, device=alpha.device)
    block_y = (ys + phase_y) // rate_y
    anchor_y = (block_y * rate_y - phase_y).clamp(0, height - 1)
    return alpha[:, anchor_y[:, None], anchor_x[None, :]]


def apply_pixel_rate_map(alpha, rate_x_map, rate_y_map, anchor_x, anchor_y,
                         coarse_coverage="strict"):
    """Reconstruct alpha from a per-pixel rate map (M3 / M2 interior schemes).

    Every pixel carries its own VRS rate; the coarse grid of each rate is
    anchored at the Gaussian's projected center (phase = anchor mod rate).
    For each (rate, phase) group, one evaluation at the block anchor pixel is
    broadcast to the pixels carrying that rate. alpha: [n, H, W].
    """
    alpha_vrs = alpha.clone()
    phase_x = anchor_x - anchor_x.div(rate_x_map, rounding_mode="floor") * rate_x_map
    phase_y = anchor_y - anchor_y.div(rate_y_map, rounding_mode="floor") * rate_y_map
    key = rate_x_map * 1000 + rate_y_map * 100 + phase_x * 10 + phase_y
    for key_value in torch.unique(key):
        key_value = int(key_value.item())
        if key_value == 1100:  # 1x1 everywhere in this group
            continue
        rx = key_value // 1000
        ry = (key_value // 100) % 10
        phx = (key_value // 10) % 10
        phy = key_value % 10
        sel = key == key_value
        rows = sel.any(dim=(1, 2))
        reconstructed = reconstruct_vrs_alpha_primitive(alpha[rows], rx, ry, phx, phy)
        reconstructed = torch.clamp(reconstructed, max=0.99)
        if coarse_coverage == "strict":
            reconstructed = torch.where(
                reconstructed >= ALPHA_THRESHOLD,
                reconstructed,
                torch.zeros_like(reconstructed),
            )
        alpha_vrs[sel] = reconstructed[sel[rows]]
    return alpha_vrs


def mahalanobis_d2(point_ids, means_2d, conic_opacity, pixel_x, pixel_y):
    """Squared Mahalanobis distance of each pixel from each Gaussian center."""
    means = means_2d[point_ids]
    conic = conic_opacity[point_ids]
    dx = means[:, 0, None, None] - pixel_x[None, None, :]
    dy = means[:, 1, None, None] - pixel_y[None, :, None]
    return (
        conic[:, 0, None, None] * dx.square()
        + conic[:, 2, None, None] * dy.square()
        + 2.0 * conic[:, 1, None, None] * dx * dy
    )


def zone_index_from_d2(d2):
    """0 = center disk, 1 = gradient ring, 2 = outer falloff/tail."""
    zone = torch.full_like(d2, 2, dtype=torch.int64)
    zone[d2 <= ZONE_D2[1]] = 1
    zone[d2 <= ZONE_D2[0]] = 0
    return zone


def anchor_aware_rates(alpha, anchor_x, anchor_y, weight, epsilon):
    """Per-pixel VRS rate bounding the actual anchor-replication error.

    The plain per-pixel criterion (local neighbour change D <= eps) does NOT
    bound the reconstruction error: the tail pixels of a tiny sub-pixel
    Gaussian have D ~ 0 yet their block anchor can land on the Gaussian core,
    inheriting alpha ~ 1. This criterion directly evaluates, for each
    candidate rate r, the anchor pixel of p's phase-anchored block and keeps
    the coarsest r whose replication error |alpha(p) - alpha(anchor)| stays
    within epsilon / weight (worst-case contrast weight).

    alpha: [n, H, W] (post support masking); anchor_x/y: [n] int64 rounded
    projected centers; weight: [n, 1] visible-change weight.
    """
    n, height, width = alpha.shape
    device = alpha.device
    xs = torch.arange(width, device=device)[None, None, :]
    ys = torch.arange(height, device=device)[None, :, None]
    rate_x = torch.ones(alpha.shape, dtype=torch.int64, device=device)
    rate_y = torch.ones_like(rate_x)
    err_x = {}
    err_y = {}
    for r in (2, 4):
        phase_x = (anchor_x - (anchor_x.div(r, rounding_mode="floor") * r))[:, None, None]
        block_x = (xs + phase_x) // r
        anchor_col = (block_x * r - phase_x).clamp(0, width - 1).expand(n, height, width)
        err_x[r] = (alpha - torch.gather(alpha, 2, anchor_col)).abs() * weight[:, :, None]
        phase_y = (anchor_y - (anchor_y.div(r, rounding_mode="floor") * r))[:, None, None]
        block_y = (ys + phase_y) // r
        anchor_row = (block_y * r - phase_y).clamp(0, height - 1).expand(n, height, width)
        err_y[r] = (alpha - torch.gather(alpha, 1, anchor_row)).abs() * weight[:, :, None]
        rate_x = torch.where(err_x[r] <= epsilon, torch.full_like(rate_x, r), rate_x)
        rate_y = torch.where(err_y[r] <= epsilon, torch.full_like(rate_y, r), rate_y)
    # Unsupported pairs (1x4/4x1) fall back to a finer rate, but the finer
    # rate anchors a DIFFERENT grid whose error can exceed the bound
    # (non-monotonic) — re-verify at the final rate and drop to 1x1 if broken.
    rate_x, rate_y = normalize_rate_pair(rate_x, rate_y)
    for r in (2, 4):
        bad = (rate_x == r) & (err_x[r] > epsilon)
        rate_x = torch.where(bad, torch.ones_like(rate_x), rate_x)
        bad = (rate_y == r) & (err_y[r] > epsilon)
        rate_y = torch.where(bad, torch.ones_like(rate_y), rate_y)

    # Corner-hole check: reconstruction replicates the 2-D CORNER anchor
    # (ax, ay), which the directional checks never bound. A diagonally
    # oriented small Gaussian can pass both directions yet have a wildly
    # different corner value. Verify the corner for the mixed pairs and
    # drop ry to 1 where broken (the pair (rx, 1) uses the x anchor only).
    def anchor_cols(r):
        phase = (anchor_x - (anchor_x.div(r, rounding_mode="floor") * r))[:, None, None]
        block = (xs + phase) // r
        return (block * r - phase).clamp(0, width - 1).expand(n, height, width)

    def anchor_rows(r):
        phase = (anchor_y - (anchor_y.div(r, rounding_mode="floor") * r))[:, None, None]
        block = (ys + phase) // r
        return (block * r - phase).clamp(0, height - 1).expand(n, height, width)

    for rx in (2, 4):
        cols = anchor_cols(rx)
        sampled_x = torch.gather(alpha, 2, cols)
        for ry in (2, 4):
            rows = anchor_rows(ry)
            corner = torch.gather(sampled_x, 1, rows)
            err_corner = (alpha - corner).abs() * weight[:, :, None]
            bad = (rate_x == rx) & (rate_y == ry) & (err_corner > epsilon)
            rate_y = torch.where(bad, torch.ones_like(rate_y), rate_y)
    return rate_x, rate_y


def quantize_sample_interval(interval):
    rate = torch.ones_like(interval, dtype=torch.int64)
    rate[interval >= 4.0] = 4
    rate[(interval >= 2.0) & (interval < 4.0)] = 2
    return rate


def formula_uniform_rates(conic_opacity, colors, epsilon, formula_mode="full"):
    """Select per-Gaussian VRS from sigma_x/y and optionally opacity/color."""
    qxx = conic_opacity[:, 0]
    qxy = conic_opacity[:, 1]
    qyy = conic_opacity[:, 2]
    opacity = conic_opacity[:, 3]
    det = qxx * qyy - qxy.square()
    det = det.clamp_min(1.0e-20)

    sigma_x = torch.sqrt((qyy / det).clamp_min(1.0e-20))
    sigma_y = torch.sqrt((qxx / det).clamp_min(1.0e-20))

    if formula_mode == "axes":
        base = torch.ones_like(opacity) * math.exp(-0.5)
    else:
        # Worst-case contrast vs any background: black Gaussians still gate
        # transmittance, so weight by max(||c||2, ||1 - c||2).
        ones = torch.ones_like(colors)
        color_weight = torch.maximum(
            colors.norm(dim=1), (ones - colors.clamp(0.0, 1.0)).norm(dim=1)
        )
        base = color_weight * opacity * math.exp(-0.5)

    max_x = base / sigma_x
    max_y = base / sigma_y

    interval_x = epsilon / max_x.clamp_min(1.0e-20)
    interval_y = epsilon / max_y.clamp_min(1.0e-20)

    rate_x = quantize_sample_interval(interval_x)
    rate_y = quantize_sample_interval(interval_y)
    rate_x, rate_y = normalize_rate_pair(rate_x, rate_y)
    return rate_x, rate_y


def exclusive_cumprod(values, dim=0):
    inclusive = torch.cumprod(values, dim=dim)
    return torch.cat((torch.ones_like(inclusive[:1]), inclusive[:-1]), dim=dim)

def composite_tile(
    point_ids, tile_x, tile_y, width, height, means_2d, conic_opacity, colors,
    background, rates_x=None, rates_y=None, scheme="golden", epsilon=None,
    vrs_alpha_limit=1.0, coarse_coverage="strict",
    m2_zone_rate_x=None, m2_zone_rate_y=None,
):
    pixel_x = tile_x + torch.arange(BLOCK_X, device=point_ids.device)
    pixel_y = tile_y + torch.arange(BLOCK_Y, device=point_ids.device)
    valid_pixel = (pixel_x < width)[None, :] & (pixel_y < height)[:, None]
    valid_flat = valid_pixel.reshape(-1)

    color_acc = torch.zeros(
        (3, BLOCK_X * BLOCK_Y), dtype=torch.float32, device=point_ids.device
    )
    transmittance = torch.ones(
        (BLOCK_X * BLOCK_Y,), dtype=torch.float32, device=point_ids.device
    )
    active = torch.ones_like(transmittance, dtype=torch.bool)

    for start in range(0, point_ids.numel(), POINT_CHUNK):
        ids = point_ids[start : start + POINT_CHUNK].long()
        alpha = alpha_for_points(ids, means_2d, conic_opacity, pixel_x, pixel_y)
        support = (alpha >= ALPHA_THRESHOLD) & valid_pixel[None, :, :]
        alpha_raw = alpha
        alpha = torch.where(support, alpha, torch.zeros_like(alpha))

        if scheme == "uniform" and rates_x is not None and rates_y is not None:
            # Primitive-granularity VRS: the coarse grid of each Gaussian is
            # anchored at its own projected center, so Gaussians sharing a
            # rate but centered at different phases are sampled independently.
            alpha_vrs = alpha.clone()
            means = means_2d[ids]
            anchor_x = torch.round(means[:, 0]).long()
            anchor_y = torch.round(means[:, 1]).long()
            rate_x_g = rates_x[ids]
            rate_y_g = rates_y[ids]
            phase_x = anchor_x - (anchor_x.div(rate_x_g, rounding_mode="floor") * rate_x_g)
            phase_y = anchor_y - (anchor_y.div(rate_y_g, rounding_mode="floor") * rate_y_g)
            group_keys = torch.stack(
                (rate_x_g, rate_y_g, phase_x, phase_y), dim=1
            )
            for group_row in torch.unique(group_keys, dim=0):
                rx, ry, ox, oy = (int(v) for v in group_row.tolist())
                if rx == 1 and ry == 1:
                    continue
                mask = (
                    (rate_x_g == rx) & (rate_y_g == ry)
                    & (phase_x == ox) & (phase_y == oy)
                )
                source = alpha_raw if coarse_coverage == "soft" else alpha
                reconstructed = reconstruct_vrs_alpha_primitive(
                    source[mask], rx, ry, ox, oy
                )
                reconstructed = torch.clamp(reconstructed, max=0.99)
                if coarse_coverage == "strict":
                    reconstructed = torch.where(
                        reconstructed >= ALPHA_THRESHOLD,
                        reconstructed,
                        torch.zeros_like(reconstructed),
                    )
                alpha_vrs[mask] = reconstructed
            alpha = alpha_vrs

        elif scheme == "interior":
            if epsilon is None:
                raise ValueError("interior VRS requires epsilon")

            # M3: per-pixel rates from the ANCHOR-AWARE criterion — the
            # coarsest rate whose phase-anchored block anchor value differs
            # from the pixel's own alpha by at most epsilon (weighted).
            # (The previous neighbour-change criterion let tail pixels of
            # sub-pixel Gaussians inherit core alpha values.)
            color_sum_i = colors[ids].clamp(0.0, 1.0).sum(dim=1, keepdim=True)
            color_l1 = torch.maximum(color_sum_i, 3.0 - color_sum_i) / 3.0
            means = means_2d[ids]
            anchor_x = torch.round(means[:, 0]).long()
            anchor_y = torch.round(means[:, 1]).long()
            rate_x, rate_y = anchor_aware_rates(
                alpha, anchor_x, anchor_y, color_l1, epsilon
            )
            rate_x, rate_y = normalize_rate_pair(rate_x, rate_y)
            low_alpha = alpha <= vrs_alpha_limit
            rate_x = torch.where(low_alpha, rate_x, torch.ones_like(rate_x))
            rate_y = torch.where(low_alpha, rate_y, torch.ones_like(rate_y))

            alpha = apply_pixel_rate_map(
                alpha, rate_x, rate_y, anchor_x[:, None, None], anchor_y[:, None, None],
                coarse_coverage=coarse_coverage,
            )

        elif scheme == "m2":
            # M2: at most ZONE_COUNT rates per Gaussian, chosen from the
            # max change inside each Mahalanobis zone (center disk /
            # gradient ring / outer falloff).
            if m2_zone_rate_x is None or m2_zone_rate_y is None:
                raise ValueError("m2 scheme requires zone rates")
            d2 = mahalanobis_d2(
                ids, means_2d, conic_opacity, pixel_x, pixel_y
            )
            zone = zone_index_from_d2(d2)
            rate_x = torch.gather(m2_zone_rate_x[ids], 1, zone.reshape(zone.shape[0], -1)).reshape(zone.shape)
            rate_y = torch.gather(m2_zone_rate_y[ids], 1, zone.reshape(zone.shape[0], -1)).reshape(zone.shape)
            low_alpha = alpha <= vrs_alpha_limit
            rate_x = torch.where(low_alpha, rate_x, torch.ones_like(rate_x))
            rate_y = torch.where(low_alpha, rate_y, torch.ones_like(rate_y))
            means = means_2d[ids]
            anchor_x = torch.round(means[:, 0]).long()
            anchor_y = torch.round(means[:, 1]).long()
            alpha = apply_pixel_rate_map(
                alpha, rate_x, rate_y, anchor_x[:, None, None], anchor_y[:, None, None],
                coarse_coverage=coarse_coverage,
            )

        alpha_flat = alpha.reshape(alpha.shape[0], -1)
        alpha_flat = torch.where(
            valid_flat[None, :].expand_as(alpha_flat),
            alpha_flat,
            torch.zeros_like(alpha_flat),
        )
        one_minus = 1.0 - alpha_flat
        start_T = transmittance[None, :]
        start_active = active[None, :]

        t_before = start_T * exclusive_cumprod(one_minus, dim=0)
        test_T = t_before * one_minus
        stop_raw = test_T < EARLY_STOP_T
        stop = stop_raw | (~start_active)
        cum_stop = torch.cummax(stop.to(torch.int8), dim=0).values
        valid_entry = ~cum_stop.bool()
        first_stop = stop & (cum_stop == 1)

        weight = t_before * alpha_flat * valid_entry
        color_acc += colors[ids].t() @ weight

        inclusive = torch.cumprod(one_minus, dim=0)
        no_stop_T = (start_T * inclusive[-1])[0]
        stopped_T = (t_before * first_stop).sum(dim=0)
        new_T = torch.where(stop.any(dim=0), stopped_T, no_stop_T)
        new_active = (~stop.any(dim=0)) & start_active[0]
        transmittance = new_T
        active = new_active

    image = color_acc + background[:, None] * transmittance[None, :]
    return image.view(3, BLOCK_Y, BLOCK_X), transmittance.view(BLOCK_Y, BLOCK_X)

def image_metrics(image, reference):
    image = image.clamp(0.0, 1.0)
    reference = reference.clamp(0.0, 1.0)
    mse = torch.mean((image - reference) ** 2)
    psnr = -10.0 * torch.log10(mse.clamp_min(1.0e-12))
    similarity = ssim(image.unsqueeze(0), reference.unsqueeze(0))
    return {"psnr": psnr.item(), "ssim": similarity.item()}

def _scheme_rows(
    scheme,
    rasterized,
    colors,
    visible,
    full_count,
    sample_count,
    rate_x,
    rate_y,
    max_x,
    max_y,
    max_alpha,
    projected_area,
    conic,
    histogram,
):
    rows = []
    for gaussian_id in torch.nonzero(visible).flatten().cpu().tolist():
        full_pixels = int(full_count[gaussian_id].item())
        vrs_samples = float(sample_count[gaussian_id].item())
        hist = histogram[gaussian_id].tolist()
        row = {
            "scheme": scheme,
            "gaussian_id": gaussian_id,
            "depth": float(rasterized.depths[gaussian_id].item()),
            "opacity_eff": float(conic[gaussian_id, 3].item()),
            "color_l1": float(colors[gaussian_id].abs().sum().item()),
            "projected_area": float(projected_area[gaussian_id].item()),
            "covered_pixel_count": full_pixels,
            "M_x": float(max_x[gaussian_id].item()),
            "M_y": float(max_y[gaussian_id].item()),
            "M": float(max(max_x[gaussian_id].item(), max_y[gaussian_id].item())),
            "max_alpha": float(max_alpha[gaussian_id].item()),
            "pixel_rate_histogram_json": json.dumps(hist),
            "vrs_sample_count": vrs_samples,
            "pixel_saving": 1.0 - (vrs_samples / full_pixels if full_pixels else 0.0),
        }
        for index, name in enumerate(RATE_NAMES):
            row[f"pixel_rate_{name}_fraction"] = (
                hist[index] / full_pixels if full_pixels else 0.0
            )
        if scheme == "uniform":
            rx, ry = int(rate_x[gaussian_id].item()), int(rate_y[gaussian_id].item())
            row.update(
                {
                    "R_x": rx,
                    "R_y": ry,
                    "rate_name": RATE_NAMES[rate_index_from_pair(rx, ry)],
                }
            )
        else:
            label = "zones" if scheme == "m2" else "per-pixel"
            row.update({"R_x": 0, "R_y": 0, "rate_name": label})
        rows.append(row)
    return rows


def run_view(
    rasterized, colors, width, height, background, epsilon, alpha_threshold,
    device, schemes=("uniform", "interior"), vrs_alpha_limit=1.0,
    min_psnr=40.0, rate_formula="gradient", formula_mode="full",
    coarse_coverage="strict",
):
    point_count = colors.shape[0]
    full_count = torch.zeros(point_count, dtype=torch.int64, device=device)
    rate_histogram = torch.zeros(point_count * len(RATE_NAMES), dtype=torch.int64, device=device)
    max_x = torch.zeros(point_count, dtype=torch.float32, device=device)
    max_y = torch.zeros(point_count, dtype=torch.float32, device=device)
    pixel_sample_count = torch.zeros(point_count, dtype=torch.float64, device=device)
    primitive_sample_count = torch.zeros(point_count, dtype=torch.float64, device=device)
    zone_sample_count = torch.zeros(point_count, dtype=torch.float64, device=device)
    max_alpha = torch.zeros(point_count, dtype=torch.float32, device=device)
    zone_max_x = torch.zeros(point_count * ZONE_COUNT, dtype=torch.float32, device=device)
    zone_max_y = torch.zeros(point_count * ZONE_COUNT, dtype=torch.float32, device=device)
    zone_pixels = torch.zeros(point_count * ZONE_COUNT, dtype=torch.int64, device=device)

    grid_width = (width + BLOCK_X - 1) // BLOCK_X
    grid_height = (height + BLOCK_Y - 1) // BLOCK_Y

    for tile_id, tile_range in enumerate(rasterized.ranges):
        start, stop = int(tile_range[0].item()), int(tile_range[1].item())
        if start == stop:
            continue
        tile_x = (tile_id % grid_width) * BLOCK_X
        tile_y = (tile_id // grid_width) * BLOCK_Y
        ids = rasterized.point_ids[start:stop]
        compute_tile_metrics(
            ids, tile_x, tile_y, width, height, rasterized.means_2d,
            rasterized.conic_opacity, colors, epsilon, alpha_threshold,
            full_count, rate_histogram, max_x, max_y, pixel_sample_count, max_alpha,
            zone_max_x, zone_max_y, zone_pixels, vrs_alpha_limit,
        )

    if rate_formula == "formula":
        uniform_rate_x, uniform_rate_y = formula_uniform_rates(
            rasterized.conic_opacity, colors, epsilon, formula_mode=formula_mode
        )
    else:
        uniform_rate_x = change_rate(max_x, epsilon)
        uniform_rate_y = change_rate(max_y, epsilon)
        uniform_rate_x, uniform_rate_y = normalize_rate_pair(uniform_rate_x, uniform_rate_y)
    uniform_rate_x[full_count == 0] = 1
    uniform_rate_y[full_count == 0] = 1
    high_alpha = max_alpha > vrs_alpha_limit
    uniform_rate_x[high_alpha] = 1
    uniform_rate_y[high_alpha] = 1

    # Primitive-granularity sample count: no screen-aligned VRS block
    # truncation; each Gaussian contributes |P_g| / (r_x * r_y) samples with
    # its coarse grid anchored at its own projected center.
    primitive_weights = 1.0 / (
        uniform_rate_x.to(dtype=torch.float64) * uniform_rate_y.to(dtype=torch.float64)
    )
    primitive_sample_count = full_count.to(dtype=torch.float64) * primitive_weights

    # M2 zone rates: per-zone rate from the max change inside each
    # Mahalanobis zone; high-alpha Gaussians fall back to 1x1 everywhere.
    zone_max_x = zone_max_x.view(point_count, ZONE_COUNT)
    zone_max_y = zone_max_y.view(point_count, ZONE_COUNT)
    zone_pixels = zone_pixels.view(point_count, ZONE_COUNT)
    m2_zone_rate_x = change_rate(zone_max_x, epsilon)
    m2_zone_rate_y = change_rate(zone_max_y, epsilon)
    m2_zone_rate_x, m2_zone_rate_y = normalize_rate_pair(m2_zone_rate_x, m2_zone_rate_y)
    m2_zone_rate_x[full_count == 0] = 1
    m2_zone_rate_y[full_count == 0] = 1
    m2_zone_rate_x[high_alpha] = 1
    m2_zone_rate_y[high_alpha] = 1
    zone_weights = 1.0 / (
        m2_zone_rate_x.to(dtype=torch.float64) * m2_zone_rate_y.to(dtype=torch.float64)
    )
    zone_sample_count = (zone_pixels.to(dtype=torch.float64) * zone_weights).sum(dim=1)

    golden_python = torch.zeros_like(rasterized.golden)
    vrs_images = {}
    scheme_results = {}
    scheme_rows = {}

    conic = rasterized.conic_opacity
    det = conic[:, 0] * conic[:, 2] - conic[:, 1].square()
    projected_area = 9.0 * math.pi * torch.rsqrt(det.clamp_min(1.0e-20))
    visible = full_count > 0
    histogram = rate_histogram.view(point_count, len(RATE_NAMES)).cpu()

    for tile_id, tile_range in enumerate(rasterized.ranges):
        start, stop = int(tile_range[0].item()), int(tile_range[1].item())
        if start == stop:
            continue
        tile_x = (tile_id % grid_width) * BLOCK_X
        tile_y = (tile_id // grid_width) * BLOCK_Y
        ids = rasterized.point_ids[start:stop]
        tile_golden, _ = composite_tile(
            ids, tile_x, tile_y, width, height, rasterized.means_2d,
            rasterized.conic_opacity, colors, background, scheme="golden",
        )
        tile_h = min(BLOCK_Y, height - tile_y)
        tile_w = min(BLOCK_X, width - tile_x)
        golden_python[:, tile_y : tile_y + tile_h, tile_x : tile_x + tile_w] = tile_golden[
            :, :tile_h, :tile_w
        ]

        for scheme in schemes:
            tile_vrs, _ = composite_tile(
                ids, tile_x, tile_y, width, height, rasterized.means_2d,
                rasterized.conic_opacity, colors, background,
                uniform_rate_x, uniform_rate_y, scheme=scheme, epsilon=epsilon,
                vrs_alpha_limit=vrs_alpha_limit, coarse_coverage=coarse_coverage,
                m2_zone_rate_x=m2_zone_rate_x, m2_zone_rate_y=m2_zone_rate_y,
            )
            if scheme not in vrs_images:
                vrs_images[scheme] = torch.zeros_like(rasterized.golden)
            vrs_images[scheme][
                :, tile_y : tile_y + tile_h, tile_x : tile_x + tile_w
            ] = tile_vrs[:, :tile_h, :tile_w]

    golden_mse = torch.mean((golden_python - rasterized.golden) ** 2).item()
    total_full = int(full_count.sum().item())

    for scheme in schemes:
        if scheme == "uniform":
            sample_count = primitive_sample_count
        elif scheme == "m2":
            sample_count = zone_sample_count
        elif scheme == "interior":
            sample_count = pixel_sample_count
        else:
            raise ValueError(f"Unknown VRS scheme: {scheme}")

        raw_metrics = image_metrics(vrs_images[scheme], rasterized.golden)
        raw_total_vrs = float(sample_count.sum().item())
        guard_applied = raw_metrics["psnr"] < min_psnr
        if guard_applied:
            vrs_images[scheme] = golden_python
            sample_count = full_count.to(dtype=torch.float64)
            metrics = image_metrics(golden_python, rasterized.golden)
        else:
            metrics = raw_metrics
        total_vrs = float(sample_count.sum().item())
        rows = _scheme_rows(
            scheme, rasterized, colors, visible, full_count, sample_count,
            uniform_rate_x, uniform_rate_y, max_x, max_y, max_alpha,
            projected_area, conic, histogram,
        )
        scheme_results[scheme] = {
            "raw_vrs_sample_count": raw_total_vrs,
            "raw_pixel_saving": (
                1.0 - raw_total_vrs / total_full if total_full else 0.0
            ),
            "raw_psnr": raw_metrics["psnr"],
            "raw_ssim": raw_metrics["ssim"],
            "quality_guard_applied": guard_applied,
            "vrs_sample_count": total_vrs,
            "pixel_saving": 1.0 - total_vrs / total_full if total_full else 0.0,
            "psnr": metrics["psnr"],
            "ssim": metrics["ssim"],
        }
        scheme_rows[scheme] = rows

    if visible.any():
        mean_x = float(max_x[visible].mean().item())
        mean_y = float(max_y[visible].mean().item())
        mean_m = float(torch.maximum(max_x[visible], max_y[visible]).mean().item())
    else:
        mean_x = mean_y = mean_m = 0.0

    return {
        "epsilon": epsilon,
        "visible_gaussians": int(visible.sum().item()),
        "tile_gaussian_pairs": rasterized.num_rendered,
        "full_pixel_count": total_full,
        "mean_M_x": mean_x,
        "mean_M_y": mean_y,
        "mean_M": mean_m,
        "rate_histogram": histogram.sum(dim=0).tolist(),
        "golden_python_mse": golden_mse,
        "schemes": scheme_results,
        "rows": scheme_rows,
        "golden_python": golden_python,
        "vrs_images": vrs_images,
    }

def synthetic_single_gaussian(device, epsilon, size=128, schemes=("uniform", "interior")):
    width = height = size
    fov = math.radians(60.0)
    tan_fov = math.tan(fov / 2.0)
    means3d = torch.tensor([[0.0, 0.0, 3.0]], dtype=torch.float32, device=device)
    colors = torch.tensor([[0.15, 0.75, 0.35]], dtype=torch.float32, device=device)
    opacities = torch.tensor([[0.85]], dtype=torch.float32, device=device)
    scales = torch.tensor([[0.42, 0.26, 0.18]], dtype=torch.float32, device=device)
    rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    background = torch.zeros((3,), dtype=torch.float32, device=device)

    view = torch.eye(4, dtype=torch.float32, device=device)
    projection = getProjectionMatrix(0.01, 100.0, fov, fov).transpose(0, 1).to(device)
    full_projection = view @ projection
    camera_position = torch.zeros((3,), dtype=torch.float32, device=device)
    rasterized = rasterize_debug(
        means3d, colors, opacities, scales, rotations, view, full_projection,
        camera_position, width, height, tan_fov, tan_fov, background, device,
    )
    return run_view(
        rasterized, colors, width, height, background, epsilon, ALPHA_THRESHOLD, device,
        schemes=schemes,
    )


def schemes_from_argument(value):
    if value == "both":
        return ("uniform", "interior")
    if value == "all":
        return ("uniform", "interior", "m2")
    return (value,)

def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_preview(path: Path, images):
    torchvision.utils.save_image(torch.stack(images), path, nrow=2, padding=2)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by diff_gaussian_rasterization")
    device = torch.device(args.device)

    if args.single_gaussian:
        output = args.output or Path("benchmark_outputs/vrs_single_gaussian")
        output.mkdir(parents=True, exist_ok=True)
        result = synthetic_single_gaussian(
            device, args.single_epsilon, args.single_size,
            schemes=schemes_from_argument(args.scheme),
        )
        schemes = tuple(result["schemes"])
        all_rows = [row for scheme in schemes for row in result["rows"][scheme]]
        write_csv(output / "per_gaussian.csv", all_rows)
        report = {
            key: value for key, value in result.items()
            if key not in ("rows", "golden_python", "vrs_images")
        }
        (output / "results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        save_preview(
            output / "preview.png",
            [result["golden_python"], *[result["vrs_images"][scheme] for scheme in schemes]],
        )
        print(json.dumps(report, indent=2))
        print(f"Saved single-Gaussian results to {output}")
        return

    if args.model_path is None:
        raise ValueError("--model_path is required unless --single_gaussian is set")
    model_path = args.model_path.resolve()
    cfg = parse_cfg(model_path / "cfg_args")
    cameras = json.loads((model_path / "cameras.json").read_text(encoding="utf-8"))
    if args.split == "test":
        selected = [camera for camera in cameras if camera.get("is_test", False)]
    elif args.split == "train":
        selected = [camera for camera in cameras if not camera.get("is_test", False)]
    else:
        selected = cameras
    if not selected:
        selected = cameras

    requested = args.num_views
    if requested <= 0 or requested >= len(selected):
        indices = list(range(len(selected)))
    elif requested == 1:
        indices = [len(selected) // 2]
    else:
        indices = [
            round(index * (len(selected) - 1) / (requested - 1))
            for index in range(requested)
        ]

    model = load_gaussian_model(model_path, args.iteration, device)
    output = args.output or model_path / "vrs_rate_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    preview_path = output / "previews"
    preview_path.mkdir(exist_ok=True)

    view_rows = []
    gaussian_rows = []
    with torch.inference_mode():
        for sequence, camera_index in enumerate(indices):
            camera = selected[camera_index]
            view, projection, camera_position, width, height, tan_x, tan_y = camera_tensors(
                camera, cfg, device
            )
            colors = view_colors(model, camera_position)
            background = torch.tensor(
                [1.0, 1.0, 1.0] if cfg.get("white_background", False) else [0.0, 0.0, 0.0],
                dtype=torch.float32,
                device=device,
            )
            rasterized = rasterize_debug(
                model.get_xyz, colors, model.get_opacity, model.get_scaling,
                model.get_rotation, view, projection, camera_position, width, height,
                tan_x, tan_y, background, device,
            )
            schemes = schemes_from_argument(args.scheme)
            for epsilon in args.epsilon:
                result = run_view(
                    rasterized, colors, width, height, background,
                    epsilon, args.alpha_threshold, device, schemes=schemes,
                    vrs_alpha_limit=args.vrs_alpha_limit,
                    min_psnr=args.min_psnr,
                    rate_formula=args.rate_formula,
                    formula_mode=args.formula_mode,
                    coarse_coverage=args.coarse_coverage,
                )
                common = {
                    key: value for key, value in result.items()
                    if key not in ("rows", "golden_python", "vrs_images", "schemes")
                }
                for scheme in schemes:
                    view_row = {
                        "view_index": camera_index,
                        "image_name": camera.get("img_name", str(camera_index)),
                        "width": width,
                        "height": height,
                        "scheme": scheme,
                        **common,
                        **result["schemes"][scheme],
                    }
                    view_rows.append(view_row)
                    for row in result["rows"][scheme]:
                        gaussian_rows.append(
                            {"view_index": camera_index, "epsilon": epsilon, **row}
                        )
                    if sequence < args.save_views:
                        save_preview(
                            preview_path
                            / f"view_{camera_index:05d}_eps_{epsilon:.6f}_{scheme}.png",
                            [rasterized.golden, result["vrs_images"][scheme]],
                        )
                    stats = result["schemes"][scheme]
                    print(
                        f"view={camera_index}, epsilon={epsilon:.6f}, scheme={scheme}, "
                        f"saving={stats['pixel_saving']:.4%}, psnr={stats['psnr']:.3f}, "
                        f"ssim={stats['ssim']:.5f}, "
                        f"golden_mse={result['golden_python_mse']:.3e}",
                        flush=True,
                    )

    write_csv(output / "per_view.csv", view_rows)
    write_csv(output / "per_gaussian.csv", gaussian_rows)
    report = {
        "model_path": str(model_path),
        "iteration": args.iteration,
        "split": args.split,
        "epsilon_list": args.epsilon,
        "scheme": args.scheme,
        "num_views": len(indices),
        "view_indices": indices,
        "alpha_threshold": args.alpha_threshold,
        "vrs_alpha_limit": args.vrs_alpha_limit,
        "min_psnr": args.min_psnr,
        "rate_formula": args.rate_formula,
        "formula_mode": args.formula_mode,
        "vrs_granularity": "primitive",
        "coarse_coverage": args.coarse_coverage,
        "device": torch.cuda.get_device_name(),
        "pytorch": torch.__version__,
        "views": view_rows,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
