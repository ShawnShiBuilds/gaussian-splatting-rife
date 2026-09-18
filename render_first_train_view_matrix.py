"""Render the first training camera for selected Gaussian-budget models.

Models are discovered from ``run_manifest.json`` files below the result root and
are rendered only when the requested point-cloud checkpoint exists.
"""

from __future__ import annotations

import json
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


SELECTED_BUDGETS = {
    500_000,
    1_000_000,
    2_000_000,
    5_000_000,
    10_000_000,
}
EVALUATION_IMAGE_SETS = ("images", "images_2", "images_4", "images_8", "images_16")


def _available_evaluation_sets(source_path: str) -> tuple[str, ...]:
    root = Path(source_path)
    return tuple(
        image_set
        for image_set in EVALUATION_IMAGE_SETS
        if (root / image_set).is_dir()
    )


def _load_first_train_camera(
    arguments: dict[str, Any], image_set_override: str | None = None
) -> tuple[Camera, tuple[int, int]]:
    source_path = arguments["source_path"]
    image_set = image_set_override or arguments.get("images", "images")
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
        native_size = source_image.size
        image = source_image.convert("RGBA" if source_image.mode == "RGBA" else "RGB")
        camera = Camera(
            native_size,
            colmap_id=info.uid,
            R=info.R,
            T=info.T,
            FoVx=info.FovX,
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
    return camera, (int(camera.image_width), int(camera.image_height))


def _discover_models(result_root: Path, iteration: int) -> list[dict[str, Any]]:
    models = []
    for manifest_path in sorted(result_root.rglob("run_manifest.json")):
        relative_parts = manifest_path.relative_to(result_root).parts
        if (
            len(relative_parts) != 4
            or relative_parts[1] not in {"images_2", "images_4"}
            or not relative_parts[2].startswith("g")
        ):
            continue
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        budget = int(manifest.get("gaussian_budget", -1))
        if budget not in SELECTED_BUDGETS:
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


def _load_previous_records(output_root: Path) -> dict[str, dict[str, Any]]:
    manifest_path = output_root / "manifest.json"
    if not manifest_path.is_file():
        return {}

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    records = {}
    for item in manifest.get("records", []):
        if item.get("evaluation_image_set") not in EVALUATION_IMAGE_SETS:
            continue
        if item.get("visible_gaussian_count") is None:
            continue
        records[str(Path(item["output"]).resolve())] = item
    return records


def main() -> None:
    parser = ArgumentParser(
        description="Render the first training view at every image-set resolution."
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--iteration", type=int, default=30_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output root (default: <result_root>/native_train_view_renders).",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Render even when an output image with matching dimensions exists.",
    )
    pipeline_group = PipelineParams(parser)
    args = parser.parse_args()

    safe_state(args.quiet)
    result_root = args.result_root.resolve()
    output_root = (
        args.output.resolve()
        if args.output is not None
        else result_root / "native_train_view_renders"
    )
    models = _discover_models(result_root, args.iteration)
    if not models:
        raise RuntimeError(f"No selected model checkpoints found below {result_root}")

    pipeline = pipeline_group.extract(args)
    previous_records = _load_previous_records(output_root)
    records: list[dict[str, Any]] = []
    camera_cache: dict[tuple[str, str, str, bool, bool], Camera] = {}
    with torch.no_grad():
        for index, model in enumerate(models, start=1):
            manifest = model["manifest"]
            model_path = model["model_path"]
            budget = model["budget"]
            relative_model = model_path.relative_to(result_root)
            arguments = manifest["arguments"]
            evaluation_sets = _available_evaluation_sets(arguments["source_path"])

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

            for evaluation_image_set in evaluation_sets:
                cache_key = (
                    arguments["source_path"],
                    evaluation_image_set,
                    arguments.get("depths", ""),
                    bool(arguments.get("eval", False)),
                    bool(arguments.get("train_test_exp", False)),
                )
                camera = camera_cache.get(cache_key)
                if camera is None:
                    camera, (width, height) = _load_first_train_camera(
                        arguments, evaluation_image_set
                    )
                    camera_cache[cache_key] = camera
                else:
                    width = int(camera.image_width)
                    height = int(camera.image_height)

                output_path = (
                    output_root
                    / relative_model
                    / evaluation_image_set
                    / f"{width}x{height}.png"
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)

                if output_path.is_file() and not args.overwrite:
                    with Image.open(output_path) as existing_image:
                        if existing_image.size == (width, height):
                            previous = previous_records.get(str(output_path))
                            if previous is None:
                                print(
                                    f"[{index}/{len(models)}] {relative_model}/"
                                    f"{evaluation_image_set} -> stale manifest, re-rendering"
                                )
                            else:
                                print(
                                    f"[{index}/{len(models)}] {relative_model}/"
                                    f"{evaluation_image_set} -> skipped"
                                )
                                records.append(previous)
                                continue

                print(
                    f"[{index}/{len(models)}] {relative_model}/"
                    f"{evaluation_image_set} -> {width}x{height}"
                )
                output = render(
                    camera,
                    gaussians,
                    pipeline,
                    background,
                    use_trained_exp=bool(arguments.get("train_test_exp", False)),
                    separate_sh=_SEPARATE_SH_AVAILABLE,
                )
                rendering = output["render"]
                torchvision.utils.save_image(rendering, output_path)
                visible_gaussian_count = int((output["radii"] > 0).sum().item())
                records.append(
                    {
                        "model_path": str(model_path),
                        "checkpoint": str(model["point_cloud"]),
                        "training_status": manifest.get("status"),
                        "gaussian_budget": budget,
                        "gaussian_count": manifest.get("gaussian_count"),
                        "visible_gaussian_count": visible_gaussian_count,
                        "training_image_set": arguments.get("images"),
                        "evaluation_image_set": evaluation_image_set,
                        "camera_index_in_train_list": 0,
                        "camera_image_name": camera.image_name,
                        "width": width,
                        "height": height,
                        "output": str(output_path),
                    }
                )
                del rendering, output

            del background, gaussians
            torch.cuda.empty_cache()

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "manifest.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "result_root": str(result_root),
                "iteration": args.iteration,
                "count": len(records),
                "selected_budgets": sorted(SELECTED_BUDGETS),
                "evaluation_image_sets": list(EVALUATION_IMAGE_SETS),
                "records": records,
            },
            file,
            indent=2,
        )
    print(f"Rendered {len(records)} images. Manifest: {summary_path}")

if __name__ == "__main__":
    main()
