"""Render the first training camera for selected Gaussian-budget models.

The output resolution is selected by Gaussian budget. Models are discovered from
``run_manifest.json`` files below the result root and are rendered only when the
requested point-cloud checkpoint exists.
"""

from __future__ import annotations

import json
import math
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import torch
import torchvision
from PIL import Image

from arguments import PipelineParams
from gaussian_renderer import GaussianModel, render
from scene.cameras import Camera
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.general_utils import safe_state

try:
    from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401

    _SEPARATE_SH_AVAILABLE = True
except ImportError:
    _SEPARATE_SH_AVAILABLE = False


DEFAULT_RESOLUTIONS = {
    500_000: (960, 540),
    5_000_000: (1920, 1080),
}


def _horizontal_fov(vertical_fov: float, width: int, height: int) -> float:
    """Derive a square-pixel horizontal FOV for an exact output aspect ratio."""
    return 2.0 * math.atan(math.tan(vertical_fov / 2.0) * width / height)


def _load_first_train_camera(
    arguments: dict[str, Any], width: int, height: int
) -> Camera:
    source_path = arguments["source_path"]
    image_set = arguments.get("images", "images")
    depths = arguments.get("depths", "")
    evaluate = bool(arguments.get("eval", False))
    train_test_exp = bool(arguments.get("train_test_exp", False))

    if os.path.exists(os.path.join(source_path, "sparse")):
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            source_path, image_set, depths, evaluate, train_test_exp
        )
    elif os.path.exists(os.path.join(source_path, "transforms_train.json")):
        scene_info = sceneLoadTypeCallbacks["Blender"](
            source_path,
            bool(arguments.get("white_background", False)),
            depths,
            evaluate,
        )
    else:
        raise RuntimeError(f"Unrecognized scene source: {source_path}")

    if not scene_info.train_cameras:
        raise RuntimeError(f"No training cameras found in {source_path}")

    info = scene_info.train_cameras[0]
    with Image.open(info.image_path) as source_image:
        image = source_image.convert("RGBA" if source_image.mode == "RGBA" else "RGB")
        return Camera(
            (width, height),
            colmap_id=info.uid,
            R=info.R,
            T=info.T,
            FoVx=_horizontal_fov(float(info.FovY), width, height),
            FoVy=info.FovY,
            depth_params=None,
            image=image,
            invdepthmap=None,
            image_name=info.image_name,
            uid=0,
            data_device=arguments.get("data_device", "cpu"),
            train_test_exp=train_test_exp,
            is_test_dataset=False,
            is_test_view=info.is_test,
        )


def _discover_models(result_root: Path, iteration: int) -> list[dict[str, Any]]:
    models = []
    for manifest_path in sorted(result_root.rglob("run_manifest.json")):
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        budget = int(manifest.get("gaussian_budget", -1))
        if budget not in DEFAULT_RESOLUTIONS:
            continue

        model_path = manifest_path.parent
        point_cloud = (
            model_path
            / "point_cloud"
            / f"iteration_{iteration}"
            / "point_cloud.ply"
        )
        if point_cloud.is_file():
            models.append(
                {
                    "manifest": manifest,
                    "model_path": model_path,
                    "point_cloud": point_cloud,
                    "budget": budget,
                }
            )
    return models


def main() -> None:
    parser = ArgumentParser(
        description="Render the first training view of 500K and 5M Gaussian models."
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--iteration", type=int, default=30_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output root (default: <result_root>/first_train_view_renders).",
    )
    parser.add_argument("--quiet", action="store_true")
    pipeline_group = PipelineParams(parser)
    args = parser.parse_args()

    safe_state(args.quiet)
    result_root = args.result_root.resolve()
    output_root = (
        args.output.resolve()
        if args.output is not None
        else result_root / "first_train_view_renders"
    )
    models = _discover_models(result_root, args.iteration)
    if not models:
        raise RuntimeError(f"No selected model checkpoints found below {result_root}")

    pipeline = pipeline_group.extract(args)
    records = []
    with torch.no_grad():
        for index, model in enumerate(models, start=1):
            manifest = model["manifest"]
            model_path = model["model_path"]
            budget = model["budget"]
            width, height = DEFAULT_RESOLUTIONS[budget]
            relative_model = model_path.relative_to(result_root)
            output_path = output_root / relative_model / f"{width}x{height}.png"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            print(
                f"[{index}/{len(models)}] {relative_model} -> "
                f"{width}x{height}"
            )
            arguments = manifest["arguments"]
            camera = _load_first_train_camera(arguments, width, height)
            gaussians = GaussianModel(int(arguments.get("sh_degree", 3)))
            gaussians.load_ply(
                str(model["point_cloud"]),
                bool(arguments.get("train_test_exp", False)),
            )
            background_color = (
                [1.0, 1.0, 1.0]
                if arguments.get("white_background", False)
                else [0.0, 0.0, 0.0]
            )
            background = torch.tensor(
                background_color, dtype=torch.float32, device="cuda"
            )
            rendering = render(
                camera,
                gaussians,
                pipeline,
                background,
                use_trained_exp=bool(arguments.get("train_test_exp", False)),
                separate_sh=_SEPARATE_SH_AVAILABLE,
            )["render"]
            torchvision.utils.save_image(rendering, output_path)

            records.append(
                {
                    "model_path": str(model_path),
                    "checkpoint": str(model["point_cloud"]),
                    "training_status": manifest.get("status"),
                    "gaussian_budget": budget,
                    "gaussian_count": manifest.get("gaussian_count"),
                    "training_image_set": arguments.get("images"),
                    "camera_index_in_train_list": 0,
                    "camera_image_name": camera.image_name,
                    "width": width,
                    "height": height,
                    "output": str(output_path),
                }
            )
            del rendering, background, gaussians, camera
            torch.cuda.empty_cache()

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "manifest.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "result_root": str(result_root),
                "iteration": args.iteration,
                "count": len(records),
                "budget_resolutions": {
                    str(budget): {"width": size[0], "height": size[1]}
                    for budget, size in DEFAULT_RESOLUTIONS.items()
                },
                "records": records,
            },
            file,
            indent=2,
        )
    print(f"Rendered {len(records)} images. Manifest: {summary_path}")


if __name__ == "__main__":
    main()
