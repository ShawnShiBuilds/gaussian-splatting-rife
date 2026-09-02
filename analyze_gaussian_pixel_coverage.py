#!/usr/bin/env python3
"""Measure per-Gaussian screen-space pixel coverage for trained 3DGS models."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData

from diff_gaussian_rasterization import _C
from utils.graphics_utils import getProjectionMatrix


DEFAULT_MODELS = (
    "bicycle_images2_30k",
    "bonsai_images2_30k",
    "counter_images2_30k",
    "garden_images2_30k",
    "kitchen_images2_30k",
    "room_images2_30k",
    "stump_images2_30k",
)

BLOCK_X = 16
BLOCK_Y = 16
ALPHA_THRESHOLD = 1.0 / 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count pixels in each visible Gaussian's alpha support before occlusion."
    )
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument(
        "--views",
        type=int,
        default=20,
        help="Uniformly sampled cameras per model; use 0 for all cameras.",
    )
    parser.add_argument("--candidate-batch", type=int, default=32768)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs/gaussian_pixel_coverage"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def aligned_offset(base_pointer: int, offset: int, alignment: int = 128) -> int:
    pointer = base_pointer + offset
    return ((pointer + alignment - 1) & ~(alignment - 1)) - base_pointer


def typed_buffer_view(
    buffer: torch.Tensor, offset: int, count: int, dtype: torch.dtype
) -> torch.Tensor:
    item_size = torch.empty((), dtype=dtype).element_size()
    return buffer.narrow(0, offset, count * item_size).view(dtype)


def parse_geometry_buffer(buffer: torch.Tensor, count: int) -> dict[str, torch.Tensor]:
    base = int(buffer.data_ptr())
    offset = 0

    offset = aligned_offset(base, offset)
    offset += count * 4  # depths
    offset = aligned_offset(base, offset)
    offset += count * 3  # clamped bools
    offset = aligned_offset(base, offset)
    internal_radii = typed_buffer_view(buffer, offset, count, torch.int32)
    offset += count * 4
    offset = aligned_offset(base, offset)
    means_2d = typed_buffer_view(buffer, offset, count * 2, torch.float32).view(count, 2)
    offset += count * 2 * 4
    offset = aligned_offset(base, offset)
    offset += count * 6 * 4  # covariance 3D
    offset = aligned_offset(base, offset)
    conic_opacity = typed_buffer_view(buffer, offset, count * 4, torch.float32).view(count, 4)
    offset += count * 4 * 4
    offset = aligned_offset(base, offset)
    offset += count * 3 * 4  # RGB
    offset = aligned_offset(base, offset)
    tiles_touched = typed_buffer_view(buffer, offset, count, torch.int32)

    return {
        "radii": internal_radii,
        "means_2d": means_2d,
        "conic_opacity": conic_opacity,
        "tiles_touched": tiles_touched,
    }


def parse_image_ranges(
    buffer: torch.Tensor, pixel_count: int, tile_count: int
) -> torch.Tensor:
    base = int(buffer.data_ptr())
    offset = aligned_offset(base, 0)
    offset += pixel_count * 4  # accumulated alpha
    offset = aligned_offset(base, offset)
    offset += pixel_count * 4  # number of contributors
    offset = aligned_offset(base, offset)
    return typed_buffer_view(buffer, offset, tile_count * 2, torch.int32).view(tile_count, 2)


def parse_sorted_point_list(buffer: torch.Tensor, count: int) -> torch.Tensor:
    offset = aligned_offset(int(buffer.data_ptr()), 0)
    return typed_buffer_view(buffer, offset, count, torch.int32)


def parse_cfg(path: Path) -> dict[str, Any]:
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


def load_model_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ply = PlyData.read(path)
    vertex = ply["vertex"]
    xyz = np.stack([vertex[name] for name in ("x", "y", "z")], axis=1).astype(np.float32)
    log_scales = np.stack(
        [vertex[name] for name in ("scale_0", "scale_1", "scale_2")], axis=1
    ).astype(np.float32)
    scales = np.exp(log_scales).astype(np.float32)
    rotations = np.stack(
        [vertex[name] for name in ("rot_0", "rot_1", "rot_2", "rot_3")], axis=1
    ).astype(np.float32)
    rotations /= np.maximum(np.linalg.norm(rotations, axis=1, keepdims=True), 1e-12)
    opacity_logits = np.asarray(vertex["opacity"], dtype=np.float32)
    opacities = (1.0 / (1.0 + np.exp(-opacity_logits))).reshape(-1, 1).astype(np.float32)
    return xyz, scales, rotations, opacities


def find_image(source_path: Path, image_dir: str, image_name: str) -> Path:
    direct = source_path / image_dir / image_name
    if direct.exists():
        return direct
    stem = Path(image_name).stem.lower()
    matches = [path for path in (source_path / image_dir).iterdir() if path.stem.lower() == stem]
    if len(matches) != 1:
        raise FileNotFoundError(f"Cannot uniquely find {image_name} below {source_path / image_dir}")
    return matches[0]


def camera_tensors(
    camera: dict[str, Any], cfg: dict[str, Any], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, float, float]:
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


def uniform_camera_indices(count: int, requested: int) -> list[int]:
    if requested <= 0 or requested >= count:
        return list(range(count))
    return sorted(set(int(round(index)) for index in np.linspace(0, count - 1, requested)))


def count_support_pixels(
    point_ids: torch.Tensor,
    tile_ids: torch.Tensor,
    means_2d: torch.Tensor,
    conic_opacity: torch.Tensor,
    width: int,
    height: int,
    grid_width: int,
    batch_size: int,
) -> tuple[int, int]:
    offsets_x = torch.arange(BLOCK_X, device=point_ids.device).repeat(BLOCK_Y)
    offsets_y = torch.arange(BLOCK_Y, device=point_ids.device).repeat_interleave(BLOCK_X)
    support_total = 0
    valid_candidate_pixels = 0

    for start in range(0, point_ids.numel(), batch_size):
        stop = min(start + batch_size, point_ids.numel())
        ids = point_ids[start:stop].long()
        tiles = tile_ids[start:stop].long()
        tile_x = (tiles % grid_width) * BLOCK_X
        tile_y = torch.div(tiles, grid_width, rounding_mode="floor") * BLOCK_Y
        pixel_x = tile_x[:, None] + offsets_x[None, :]
        pixel_y = tile_y[:, None] + offsets_y[None, :]
        inside = (pixel_x < width) & (pixel_y < height)

        mean = means_2d[ids]
        conic = conic_opacity[ids]
        dx = mean[:, 0, None] - pixel_x
        dy = mean[:, 1, None] - pixel_y
        power = (
            -0.5 * (conic[:, 0, None] * dx.square() + conic[:, 2, None] * dy.square())
            - conic[:, 1, None] * dx * dy
        )
        alpha = conic[:, 3, None] * torch.exp(power)
        support_total += int((inside & (power <= 0.0) & (alpha >= ALPHA_THRESHOLD)).sum().item())
        valid_candidate_pixels += int(inside.sum().item())

    return support_total, valid_candidate_pixels


def continuous_areas(conic_opacity: torch.Tensor, visible: torch.Tensor) -> tuple[float, float]:
    conic = conic_opacity[visible]
    determinant = conic[:, 0] * conic[:, 2] - conic[:, 1].square()
    valid = (determinant > 0.0) & (conic[:, 3] >= ALPHA_THRESHOLD)
    sqrt_cov_determinant = torch.rsqrt(determinant[valid])
    alpha_extent = 2.0 * torch.log(conic[valid, 3] / ALPHA_THRESHOLD)
    alpha_area = math.pi * alpha_extent * sqrt_cov_determinant
    sigma3_area = 9.0 * math.pi * torch.rsqrt(determinant[determinant > 0.0])
    return float(alpha_area.sum().item()), float(sigma3_area.sum().item())


def analyze_view(
    camera: dict[str, Any],
    cfg: dict[str, Any],
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    candidate_batch: int,
    debug: bool,
) -> dict[str, Any]:
    means, scales, rotations, opacities = tensors
    view, projection, camera_position, width, height, tan_fov_x, tan_fov_y = camera_tensors(
        camera, cfg, device
    )
    count = means.shape[0]
    empty = torch.empty((0,), dtype=torch.float32, device=device)
    colors = torch.zeros((count, 3), dtype=torch.float32, device=device)
    background = torch.zeros((3,), dtype=torch.float32, device=device)

    started = time.perf_counter()
    with torch.no_grad():
        common_args = (
            background,
            means,
            colors,
            opacities,
            scales,
            rotations,
            1.0,
            empty,
            view,
            projection,
            float(tan_fov_x),
            float(tan_fov_y),
            height,
            width,
            empty,
            3,
            camera_position,
            False,
        )
        try:
            result = _C.rasterize_gaussians(*common_args, False, debug)
        except TypeError as error:
            if "incompatible function arguments" not in str(error):
                raise
            result = _C.rasterize_gaussians(*common_args, debug)
        num_rendered = int(result[0])
        if result[2].dtype == torch.int32 and result[2].numel() == count:
            _, _, radii, geometry, binning, image, _ = result
        elif result[3].dtype == torch.int32 and result[3].numel() == count:
            _, _, _, radii, geometry, binning, image = result
        else:
            raise RuntimeError("Unrecognized diff_gaussian_rasterization forward ABI")
        if debug:
            print(
                "  buffers:",
                f"radii={tuple(radii.shape)}/{radii.dtype}",
                f"geometry={tuple(geometry.shape)}/{geometry.dtype}",
                f"binning={tuple(binning.shape)}/{binning.dtype}",
                f"image={tuple(image.shape)}/{image.dtype}",
                flush=True,
            )

        geometry_fields = parse_geometry_buffer(geometry, count)
        visible = radii > 0
        visible_count = int(visible.sum().item())
        alpha_area_sum, sigma3_area_sum = continuous_areas(
            geometry_fields["conic_opacity"], visible
        )

        grid_width = (width + BLOCK_X - 1) // BLOCK_X
        grid_height = (height + BLOCK_Y - 1) // BLOCK_Y
        ranges = parse_image_ranges(image, width * height, grid_width * grid_height)
        tile_counts = ranges[:, 1] - ranges[:, 0]
        if int(tile_counts.sum().item()) != int(num_rendered):
            raise RuntimeError("ImageState tile ranges do not match num_rendered")
        tile_ids = torch.repeat_interleave(
            torch.arange(grid_width * grid_height, device=device, dtype=torch.int32), tile_counts.long()
        )
        point_ids = parse_sorted_point_list(binning, int(num_rendered))
        support_sum, candidate_pixel_sum = count_support_pixels(
            point_ids,
            tile_ids,
            geometry_fields["means_2d"],
            geometry_fields["conic_opacity"],
            width,
            height,
            grid_width,
            candidate_batch,
        )

    elapsed = time.perf_counter() - started
    return {
        "camera_id": camera["id"],
        "image_name": camera["img_name"],
        "width": width,
        "height": height,
        "gaussian_count": count,
        "visible_gaussians": visible_count,
        "visibility_fraction": visible_count / count,
        "tile_gaussian_pairs": int(num_rendered),
        "candidate_pixels": candidate_pixel_sum,
        "support_pixels": support_sum,
        "mean_support_pixels": support_sum / visible_count if visible_count else 0.0,
        "mean_continuous_alpha_area": alpha_area_sum / visible_count if visible_count else 0.0,
        "mean_continuous_3sigma_area": sigma3_area_sum / visible_count if visible_count else 0.0,
        "elapsed_seconds": elapsed,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(model: str, iteration: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    visible = sum(row["visible_gaussians"] for row in rows)
    support = sum(row["support_pixels"] for row in rows)
    gaussian_count = rows[0]["gaussian_count"]
    return {
        "model": model,
        "iteration": iteration,
        "views_sampled": len(rows),
        "resolution": f'{rows[0]["width"]}x{rows[0]["height"]}',
        "gaussian_count": gaussian_count,
        "visible_gaussian_view_pairs": visible,
        "mean_visible_gaussians_per_view": visible / len(rows),
        "mean_visibility_fraction": sum(row["visibility_fraction"] for row in rows) / len(rows),
        "mean_support_pixels": support / visible,
        "min_view_mean_support_pixels": min(row["mean_support_pixels"] for row in rows),
        "max_view_mean_support_pixels": max(row["mean_support_pixels"] for row in rows),
        "mean_continuous_alpha_area": sum(
            row["mean_continuous_alpha_area"] * row["visible_gaussians"] for row in rows
        )
        / visible,
        "mean_continuous_3sigma_area": sum(
            row["mean_continuous_3sigma_area"] * row["visible_gaussians"] for row in rows
        )
        / visible,
        "mean_tile_candidate_pixels": sum(row["candidate_pixels"] for row in rows) / visible,
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
    }


def draw_chart(path: Path, summaries: list[dict[str, Any]]) -> None:
    width, height = 1100, 620
    left, right, top, bottom = 115, 45, 55, 115
    canvas = Image.new("RGB", (width, height), (249, 249, 247))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    values = [float(row["mean_support_pixels"]) for row in summaries]
    maximum = max(values) * 1.12
    plot_width = width - left - right
    plot_height = height - top - bottom
    draw.line((left, top, left, top + plot_height), fill=(40, 40, 40), width=2)
    draw.line((left, top + plot_height, left + plot_width, top + plot_height), fill=(40, 40, 40), width=2)
    draw.text((left, 18), "Mean per-Gaussian pixel support (alpha >= 1/255)", fill=(25, 25, 25), font=font)

    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height - plot_height * tick / 5
        draw.line((left, y, left + plot_width, y), fill=(220, 220, 216), width=1)
        draw.text((20, y - 7), f"{value:.0f}", fill=(55, 55, 55), font=font)

    slot = plot_width / len(summaries)
    bar_width = slot * 0.58
    colors = ((51, 105, 159), (70, 140, 112), (205, 129, 48), (180, 75, 78))
    for index, (summary, value) in enumerate(zip(summaries, values)):
        x0 = left + index * slot + (slot - bar_width) / 2
        x1 = x0 + bar_width
        y0 = top + plot_height - value / maximum * plot_height
        draw.rectangle((x0, y0, x1, top + plot_height), fill=colors[index % len(colors)])
        label = re.sub(r"_images2_30k$", "", str(summary["model"]))
        draw.text((x0, top + plot_height + 16), label, fill=(35, 35, 35), font=font)
        draw.text((x0, y0 - 20), f"{value:.1f}", fill=(25, 25, 25), font=font)
    canvas.save(path)


def write_readme(
    path: Path,
    summaries: list[dict[str, Any]],
    iteration: int,
    views_requested: int,
    elapsed: float,
) -> None:
    lines = [
        "# Trained 3DGS Gaussian pixel coverage",
        "",
        "## Definition",
        "",
        "A Gaussian covers pixel `p` when its individual pre-occlusion alpha satisfies",
        "`opacity * exp(-0.5 * d^T Q d) >= 1/255`, exactly matching the alpha rejection",
        "threshold in `cuda_rasterizer/forward.cu`. Pixels are counted at integer centers and",
        "clipped to the rendered image. The denominator is all visible Gaussian-camera pairs",
        "(`radii > 0`). Occlusion/early transmittance termination is intentionally excluded.",
        "",
        "The continuous alpha-area column is the unclipped analytic ellipse area",
        "`2*pi*ln(opacity*255)*sqrt(det(Sigma_2D))`. The 3-sigma column is the common",
        "opacity-independent area `9*pi*sqrt(det(Sigma_2D))`.",
        "",
        "## Sampling",
        "",
        f"- Iteration: `{iteration}`.",
        f"- Cameras per model: `{views_requested}` uniformly spaced cameras (`0` means all).",
        "- Dataset family: Mip-NeRF 360, trained with `images_2` and `resolution=2`.",
        "- Rasterizer antialiasing: disabled, matching the saved training configuration.",
        "- Model means are weighted by visible Gaussian-camera pairs, not equally by camera.",
        "",
        "## Results",
        "",
        "| Model | Resolution | Gaussians | Mean visible/view | Mean support pixels | View range | Analytic alpha area | 3-sigma area |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f'| {row["model"]} | {row["resolution"]} | {row["gaussian_count"]:,} | '
            f'{row["mean_visible_gaussians_per_view"]:,.0f} | {row["mean_support_pixels"]:.3f} | '
            f'{row["min_view_mean_support_pixels"]:.1f}-{row["max_view_mean_support_pixels"]:.1f} | '
            f'{row["mean_continuous_alpha_area"]:.3f} | {row["mean_continuous_3sigma_area"]:.3f} |'
        )
    total_visible = sum(row["visible_gaussian_view_pairs"] for row in summaries)
    overall_support = sum(
        row["mean_support_pixels"] * row["visible_gaussian_view_pairs"] for row in summaries
    )
    lines.extend(
        [
            "",
            f"Across all models, the visible-pair-weighted mean is `{overall_support / total_visible:.3f}` pixels.",
            f"Total analysis runtime: `{elapsed:.1f}` seconds.",
            "",
            "`summary.csv` contains model aggregates and `per_view.csv` contains every sampled camera.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.views < 0:
        raise ValueError("--views must be non-negative")
    if args.candidate_batch <= 0:
        raise ValueError("--candidate-batch must be positive")
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA is required by diff_gaussian_rasterization")

    device = torch.device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_view_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    total_started = time.perf_counter()

    for model_name in args.models:
        model_path = args.output_root / model_name
        cfg = parse_cfg(model_path / "cfg_args")
        cameras = json.loads((model_path / "cameras.json").read_text(encoding="utf-8"))
        indices = uniform_camera_indices(len(cameras), args.views)
        ply_path = model_path / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
        print(f"[{model_name}] Loading {ply_path}", flush=True)
        arrays = load_model_arrays(ply_path)
        tensors = tuple(torch.from_numpy(array).to(device) for array in arrays)
        model_rows = []

        for sequence, camera_index in enumerate(indices, start=1):
            torch.cuda.empty_cache()
            print(
                f"[{model_name}] View {sequence}/{len(indices)}: {cameras[camera_index]['img_name']}",
                flush=True,
            )
            row = analyze_view(
                cameras[camera_index], cfg, tensors, device, args.candidate_batch, args.debug
            )
            row = {"model": model_name, "camera_index": camera_index, **row}
            model_rows.append(row)
            all_view_rows.append(row)
            print(
                f"  visible={row['visible_gaussians']:,}, mean={row['mean_support_pixels']:.3f} px, "
                f"time={row['elapsed_seconds']:.1f}s",
                flush=True,
            )

        summaries.append(summarize(model_name, args.iteration, model_rows))
        del tensors, arrays
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - total_started
    write_csv(output_dir / "per_view.csv", all_view_rows)
    write_csv(output_dir / "summary.csv", summaries)
    draw_chart(output_dir / "coverage_comparison.png", summaries)
    write_readme(output_dir / "README.md", summaries, args.iteration, args.views, elapsed)
    print(f"Wrote analysis to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
