#!/usr/bin/env python3
"""Render a 3DGS view with Morton-block world-space AABB wireframes."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from arguments import ModelParams, PipelineParams, get_combined_args
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene import Scene
from gaussian_renderer import GaussianModel
from utils.general_utils import safe_state
from utils.sh_utils import eval_sh
from utils.morton_blocks import DEFAULT_MORTON_BITS, GaussianBlock, build_morton_blocks

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except ImportError:
    SPARSE_ADAM_AVAILABLE = False


BLOCK_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (255, 48, 48),
    (64, 255, 64),
    (80, 128, 255),
    (255, 232, 48),
    (48, 255, 224),
    (255, 64, 208),
    (255, 144, 32),
    (176, 255, 32),
    (32, 255, 144),
    (32, 176, 255),
    (176, 64, 255),
    (255, 48, 128),
)

# Binary x/y/z corner masks; edges differ in exactly one bit.
BOX_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
)


def parse_block_indices(value: str | None, block_count: int) -> List[int] | None:
    """Parse comma-separated indices and inclusive ranges such as ``0,3-5``."""
    if value is None or value.strip() == "":
        return None
    selected: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left_text, right_text = part.split("-", 1)
            left, right = int(left_text), int(right_text)
            if left > right:
                raise argparse.ArgumentTypeError(f"invalid block range {part!r}")
            selected.extend(range(left, right + 1))
        else:
            selected.append(int(part))
    if not selected:
        raise argparse.ArgumentTypeError("block index selection is empty")
    invalid = sorted({index for index in selected if index < 0 or index >= block_count})
    if invalid:
        raise argparse.ArgumentTypeError(
            f"block indices out of range [0, {block_count - 1}]: {invalid[:10]}"
        )
    return sorted(set(selected))


def aabb_corners(block: GaussianBlock) -> np.ndarray:
    """Return the eight corners of a world-space AABB."""
    lower = np.asarray(block.aabb_min, dtype=np.float64)
    upper = np.asarray(block.aabb_max, dtype=np.float64)
    x = (lower[0], upper[0])
    y = (lower[1], upper[1])
    z = (lower[2], upper[2])
    return np.asarray(
        [
            [x[i], y[j], z[k]]
            for k in (0, 1)
            for j in (0, 1)
            for i in (0, 1)
        ],
        dtype=np.float64,
    )


def project_points(points: np.ndarray, camera) -> Tuple[np.ndarray, np.ndarray]:
    """Project world points with a 3DGS camera's full projection matrix."""
    projection = camera.full_proj_transform.detach().cpu().numpy().astype(np.float64)
    homogeneous = np.concatenate(
        (points, np.ones((points.shape[0], 1), dtype=np.float64)), axis=1
    )
    clip = homogeneous @ projection
    denominator = clip[:, 3]
    valid = (
        (denominator > 1e-8)
        & np.isfinite(clip).all(axis=1)
        & (clip[:, 2] >= 0.0)
    )
    safe_denominator = np.where(valid, denominator, 1.0)
    ndc_x = clip[:, 0] / safe_denominator
    ndc_y = clip[:, 1] / safe_denominator
    pixels = np.column_stack(
        (
            ((ndc_x + 1.0) * camera.image_width - 1.0) * 0.5,
            ((1.0 - ndc_y) * camera.image_height - 1.0) * 0.5,
        )
    )
    pixels[~valid] = np.nan
    return pixels, valid


def draw_block_wireframes(
    image: Image.Image,
    blocks: Sequence[GaussianBlock],
    camera,
    *,
    selected_indices: Iterable[int] | None = None,
    line_width: int = 2,
    line_alpha: float = 0.85,
) -> Tuple[Image.Image, int]:
    """Draw projected AABB wireframes on a copy of ``image``.

    A block is skipped when any corner is behind the camera or fails to
    project. This avoids drawing misleading edges for boxes that straddle the
    near plane. Returns the number of drawn blocks.
    """
    if not 0.0 <= line_alpha <= 1.0:
        raise ValueError("line_alpha must be in [0, 1]")
    if line_width <= 0:
        raise ValueError("line_width must be positive")

    image = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    indices = range(len(blocks)) if selected_indices is None else selected_indices
    drawn = 0

    for block_index in indices:
        block = blocks[block_index]
        corners = aabb_corners(block)
        pixels, valid = project_points(corners, camera)
        if not np.all(valid) or not np.isfinite(pixels).all():
            continue
        # Ignore boxes whose projected corners are all far outside the canvas.
        width, height = image.size
        if (
            np.max(pixels[:, 0]) < -2.0 * max(width, height)
            or np.min(pixels[:, 0]) > 3.0 * max(width, height)
            or np.max(pixels[:, 1]) < -2.0 * max(width, height)
            or np.min(pixels[:, 1]) > 3.0 * max(width, height)
        ):
            continue

        color = BLOCK_COLORS[block_index % len(BLOCK_COLORS)]
        rgba = (*color, int(round(255.0 * line_alpha)))
        points = [(float(x), float(y)) for x, y in pixels]
        for first, second in BOX_EDGES:
            draw.line((points[first], points[second]), fill=rgba, width=line_width)
        drawn += 1

    return Image.alpha_composite(image, overlay), drawn

def _rasterization_settings(camera, gaussians, pipeline, background, scaling_modifier=1.0):
    """Build raster settings across installed 3DGS extension versions."""
    fields = set(GaussianRasterizationSettings._fields)
    settings = {
        "image_height": int(camera.image_height),
        "image_width": int(camera.image_width),
        "tanfovx": math.tan(camera.FoVx * 0.5),
        "tanfovy": math.tan(camera.FoVy * 0.5),
        "bg": background,
        "scale_modifier": scaling_modifier,
        "viewmatrix": camera.world_view_transform,
        "projmatrix": camera.full_proj_transform,
        "sh_degree": gaussians.active_sh_degree,
        "campos": camera.camera_center,
        "prefiltered": False,
        "debug": pipeline.debug,
    }
    # Newer extension versions require these optional quality controls. The
    # preview intentionally uses neutral defaults so it renders standard 3DGS.
    if "antialiasing" in fields:
        settings["antialiasing"] = getattr(pipeline, "antialiasing", False)
    if "filter_variance" in fields:
        settings["filter_variance"] = 0.0
    if "alpha_threshold" in fields:
        settings["alpha_threshold"] = 0.0
    if "coverage_floor" in fields:
        settings["coverage_floor"] = False
    return GaussianRasterizationSettings(**settings)


def _render_view(camera, gaussians, pipeline, background, *, use_trained_exp=False, separate_sh=False):
    """Render one view without depending on an exact rasterizer API version."""
    screenspace_points = torch.zeros_like(
        gaussians.get_xyz, dtype=gaussians.get_xyz.dtype, device="cuda"
    )
    rasterizer = GaussianRasterizer(
        raster_settings=_rasterization_settings(camera, gaussians, pipeline, background)
    )

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipeline.compute_cov3D_python:
        cov3D_precomp = gaussians.get_covariance()
    else:
        scales = gaussians.get_scaling
        rotations = gaussians.get_rotation

    shs = None
    colors_precomp = None
    dc = None
    if pipeline.convert_SHs_python:
        shs_view = gaussians.get_features.transpose(1, 2).view(
            -1, 3, (gaussians.max_sh_degree + 1) ** 2
        )
        direction = gaussians.get_xyz - camera.camera_center.repeat(gaussians.get_xyz.shape[0], 1)
        direction = direction / direction.norm(dim=1, keepdim=True)
        colors_precomp = torch.clamp_min(
            eval_sh(gaussians.active_sh_degree, shs_view, direction) + 0.5, 0.0
        )
    elif separate_sh:
        dc = gaussians.get_features_dc
        shs = gaussians.get_features_rest
    else:
        shs = gaussians.get_features

    rasterizer_kwargs = {
        "means3D": gaussians.get_xyz,
        "means2D": screenspace_points,
        "colors_precomp": colors_precomp,
        "opacities": gaussians.get_opacity,
        "scales": scales,
        "rotations": rotations,
        "cov3D_precomp": cov3D_precomp,
    }
    if separate_sh:
        rendered_image, _, _ = rasterizer(dc=dc, shs=shs, **rasterizer_kwargs)
    else:
        rendered_image, _, _ = rasterizer(shs=shs, **rasterizer_kwargs)

    if use_trained_exp:
        exposure = gaussians.get_exposure_from_name(camera.image_name)
        rendered_image = (
            torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1)
            + exposure[:3, 3, None, None]
        )
    return rendered_image.clamp(0.0, 1.0)

def tensor_to_pil(rendering: torch.Tensor) -> Image.Image:
    """Convert a CHW RGB rendering tensor to a PIL image."""
    image = rendering.detach().cpu().clamp(0.0, 1.0)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("expected a CHW RGB rendering")
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _camera_list(scene: Scene, camera_set: str):
    return scene.getTestCameras() if camera_set == "test" else scene.getTrainCameras()


def render_block_preview(args, model, pipeline) -> dict:
    with torch.no_grad():
        gaussians = GaussianModel(model.sh_degree)
        scene = Scene(model, gaussians, load_iteration=args.iteration, shuffle=False)
        cameras = _camera_list(scene, args.camera_set)
        if not cameras:
            raise RuntimeError(f"no {args.camera_set} cameras are available")
        if args.camera_index < 0 or args.camera_index >= len(cameras):
            raise RuntimeError(
                f"camera index {args.camera_index} is out of range [0, {len(cameras) - 1}]"
            )
        camera = cameras[args.camera_index]

        background_color = [1.0, 1.0, 1.0] if model.white_background else [0.0, 0.0, 0.0]
        background = torch.tensor(background_color, dtype=torch.float32, device="cuda")
        rendering = _render_view(
            camera,
            gaussians,
            pipeline,
            background,
            use_trained_exp=model.train_test_exp,
            separate_sh=SPARSE_ADAM_AVAILABLE,
        )

        positions = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
        scales = gaussians.get_scaling.detach().cpu().numpy().astype(np.float64)
        rotations = gaussians.get_rotation.detach().cpu().numpy().astype(np.float64)
        blocks, _, morton_report = build_morton_blocks(
            positions,
            scales,
            rotations,
            block_size=args.block_size,
            sigma=args.aabb_sigma,
            bits=args.morton_bits,
        )
        selected = parse_block_indices(args.block_indices, len(blocks))

        base_image = tensor_to_pil(rendering)
        preview_image, drawn_count = draw_block_wireframes(
            base_image,
            blocks,
            camera,
            selected_indices=selected,
            line_width=args.line_width,
            line_alpha=args.line_alpha,
        )

        os.makedirs(args.output_path, exist_ok=True)
        base_path = os.path.join(args.output_path, "render.png")
        preview_path = os.path.join(args.output_path, "block_preview.png")
        base_image.save(base_path)
        preview_image.save(preview_path)

        selected_blocks = blocks if selected is None else [blocks[i] for i in selected]
        manifest = {
            "schema_version": 1,
            "model_path": model.model_path,
            "iteration": scene.loaded_iter,
            "camera_set": args.camera_set,
            "camera_index": args.camera_index,
            "camera_name": str(camera.image_name),
            "view_resolution": [camera.image_width, camera.image_height],
            **morton_report,
            "selected_block_count": len(selected_blocks),
            "drawn_block_count": drawn_count,
            "line_width": args.line_width,
            "line_alpha": args.line_alpha,
            "block_indices": selected,
            "block_palette": [list(color) for color in BLOCK_COLORS],
            "blocks": [
                {
                    **block.as_dict(),
                    "color_rgb": list(BLOCK_COLORS[block.index % len(BLOCK_COLORS)]),
                }
                for block in selected_blocks
            ],
            "outputs": {
                "base_render": base_path,
                "block_preview": preview_path,
            },
            "note": (
                "Blocks are contiguous ranges in stable Morton order. AABBs are "
                "expanded by the requested sigma-level ellipsoid support. Block "
                "colors repeat over a 12-color palette."
            ),
        }
        manifest_path = os.path.join(args.output_path, "blocks.json")
        with open(manifest_path, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)

        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Morton-block AABB preview")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--camera_set", choices=("train", "test"), default="train")
    parser.add_argument("--camera_index", default=0, type=int)
    parser.add_argument("--block_size", default=1024, type=int, help="Gaussians per contiguous Morton block")
    parser.add_argument("--morton_bits", default=DEFAULT_MORTON_BITS, type=int)
    parser.add_argument("--aabb_sigma", default=3.0, type=float, help="Ellipsoid support level used to expand each AABB")
    parser.add_argument("--block_indices", default="", type=str, help="Optional comma/range list, e.g. 0,3-5; default draws all blocks")
    parser.add_argument("--line_width", default=2, type=int)
    parser.add_argument("--line_alpha", default=0.85, type=float)
    parser.add_argument("--output_path", default="", type=str)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    if not args.output_path:
        args.output_path = os.path.join(
            args.model_path, "block_preview", f"block_{args.block_size}"
        )
    print(f"Rendering block preview for {args.model_path}")
    safe_state(args.quiet)
    manifest = render_block_preview(args, model.extract(args), pipeline.extract(args))
    print(
        f"Wrote {manifest['drawn_block_count']} / {manifest['selected_block_count']} "
        f"block wireframes to {manifest['outputs']['block_preview']}"
    )


if __name__ == "__main__":
    main()






