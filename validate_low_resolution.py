import csv
import json
import os
from argparse import ArgumentParser
from copy import copy
from statistics import mean

import torch
import torchvision

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import safe_state
from utils.low_resolution import (
    calculate_psnr,
    classify_result,
    make_camera_args,
    resolve_low_resolution_filter_variance,
    summarize_gaussian_stats,
    super_resolve,
)


def select_camera_infos(scene, split):
    if split == "train":
        return list(scene.scene_info.train_cameras), False, False
    if split == "test":
        if scene.scene_info.test_cameras:
            return list(scene.scene_info.test_cameras), True, False
        return list(scene.scene_info.train_cameras), False, True
    infos = list(scene.scene_info.train_cameras) + list(scene.scene_info.test_cameras)
    return infos, False, False


def render_view(view, gaussians, pipeline, background, train_test_exp):
    with torch.no_grad():
        package = render(
            view,
            gaussians,
            pipeline,
            background,
            use_trained_exp=train_test_exp,
        )
    return package


def main():
    parser = ArgumentParser(description="Validate low-resolution rendering plus super-resolution")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--reference_width", default=1080, type=int)
    parser.add_argument("--low_width", default=540, type=int)
    parser.add_argument("--super_resolution_mode", choices=("nearest", "bilinear", "bicubic"), default="bilinear")
    parser.add_argument("--max_views", default=0, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    if args.reference_width <= 0 or args.low_width <= 0:
        raise ValueError("reference_width and low_width must be positive")
    if args.low_width >= args.reference_width:
        raise ValueError("low_width must be smaller than reference_width")
    if args.max_views < 0:
        raise ValueError("max_views cannot be negative")

    downsample_factor = args.reference_width / args.low_width
    dataset = model.extract(args)
    base_pipeline = pipeline.extract(args)
    corrected_filter_variance = resolve_low_resolution_filter_variance(
        base_pipeline.raster_filter_variance,
        downsample_factor,
    )

    safe_state(args.quiet)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False,
        resolution_scales=[],
    )

    camera_infos, is_test_dataset, split_fallback = select_camera_infos(scene, args.split)
    if not camera_infos:
        raise RuntimeError("No cameras are available for the requested split")
    if args.max_views:
        camera_infos = camera_infos[: args.max_views]

    reference_args = make_camera_args(dataset, args.reference_width)
    low_args = make_camera_args(dataset, args.low_width)
    reference_views = cameraList_from_camInfos(
        camera_infos,
        1.0,
        reference_args,
        scene.scene_info.is_nerf_synthetic,
        is_test_dataset,
    )
    low_views = cameraList_from_camInfos(
        camera_infos,
        1.0,
        low_args,
        scene.scene_info.is_nerf_synthetic,
        is_test_dataset,
    )

    reference_pipeline = copy(base_pipeline)
    direct_pipeline = copy(base_pipeline)
    corrected_pipeline = copy(base_pipeline)
    direct_pipeline.raster_filter_variance = base_pipeline.raster_filter_variance
    corrected_pipeline.raster_filter_variance = corrected_filter_variance

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    output_root = os.path.abspath(args.output_path)
    directories = {
        "reference": os.path.join(output_root, "reference_1080p"),
        "direct_low": os.path.join(output_root, "direct_540p"),
        "corrected_low": os.path.join(output_root, "corrected_540p"),
        "direct_sr": os.path.join(output_root, "direct_super_resolution"),
        "corrected_sr": os.path.join(output_root, "corrected_super_resolution"),
    }
    for directory in directories.values():
        os.makedirs(directory, exist_ok=True)

    rows = []
    for index, (reference_view, low_view) in enumerate(zip(reference_views, low_views)):
        if reference_view.image_name != low_view.image_name:
            raise RuntimeError("Reference and low-resolution camera lists do not match")
        filename = f"{index:05d}.png"

        reference_package = render_view(
            reference_view,
            gaussians,
            reference_pipeline,
            background,
            dataset.train_test_exp,
        )
        direct_package = render_view(
            low_view,
            gaussians,
            direct_pipeline,
            background,
            dataset.train_test_exp,
        )
        corrected_package = render_view(
            low_view,
            gaussians,
            corrected_pipeline,
            background,
            dataset.train_test_exp,
        )

        reference_image = reference_package["render"].detach().cpu()
        direct_image = direct_package["render"].detach().cpu()
        corrected_image = corrected_package["render"].detach().cpu()
        target_size = (reference_image.shape[1], reference_image.shape[2])
        if direct_image.shape[1:] != (target_size[0] // 2, target_size[1] // 2):
            print(
                "Warning: low-resolution dimensions are not exactly half the reference "
                f"for view {reference_view.image_name}: "
                f"{tuple(direct_image.shape[1:])} vs {target_size}"
            )

        direct_sr = super_resolve(
            direct_image,
            target_size,
            args.super_resolution_mode,
        )
        corrected_sr = super_resolve(
            corrected_image,
            target_size,
            args.super_resolution_mode,
        )

        psnr_direct = calculate_psnr(direct_sr, reference_image)
        psnr_corrected = calculate_psnr(corrected_sr, reference_image)
        gain_db = psnr_corrected - psnr_direct
        stats = summarize_gaussian_stats(
            reference_package["radii"].detach().cpu(),
            direct_package["radii"].detach().cpu(),
            corrected_package["radii"].detach().cpu(),
        )
        row = {
            "view": str(reference_view.image_name),
            "reference_resolution": [int(reference_image.shape[2]), int(reference_image.shape[1])],
            "low_resolution": [int(direct_image.shape[2]), int(direct_image.shape[1])],
            "psnr_direct_sr": psnr_direct,
            "psnr_corrected_sr": psnr_corrected,
            "gain_db": gain_db,
            "gaussian_stats": stats,
            "diagnosis": classify_result(gain_db, stats),
        }
        rows.append(row)

        torchvision.utils.save_image(reference_image, os.path.join(directories["reference"], filename))
        torchvision.utils.save_image(direct_image, os.path.join(directories["direct_low"], filename))
        torchvision.utils.save_image(corrected_image, os.path.join(directories["corrected_low"], filename))
        torchvision.utils.save_image(direct_sr, os.path.join(directories["direct_sr"], filename))
        torchvision.utils.save_image(corrected_sr, os.path.join(directories["corrected_sr"], filename))
        print(
            f"[{index + 1}/{len(reference_views)}] {reference_view.image_name}: "
            f"direct={psnr_direct:.4f} dB, corrected={psnr_corrected:.4f} dB, "
            f"gain={gain_db:+.4f} dB"
        )

    summary = {
        "psnr_direct_sr": mean(row["psnr_direct_sr"] for row in rows),
        "psnr_corrected_sr": mean(row["psnr_corrected_sr"] for row in rows),
        "gain_db": mean(row["gain_db"] for row in rows),
    }
    for key in (
        "reference_contributing",
        "direct_contributing",
        "corrected_contributing",
        "direct_coverage_loss_count",
        "corrected_coverage_loss_count",
        "corrected_subpixel_count",
        "direct_coverage_loss_rate",
        "corrected_coverage_loss_rate",
        "corrected_subpixel_rate",
        "corrected_radius_ratio",
    ):
        summary[key] = mean(row["gaussian_stats"][key] for row in rows)
    summary["diagnosis"] = classify_result(summary["gain_db"], summary)

    report = {
        "model_path": dataset.model_path,
        "source_path": dataset.source_path,
        "model_uses_opacity_sh": gaussians.uses_opacity_sh,
        "split": args.split,
        "split_fallback_to_train": split_fallback,
        "view_count": len(rows),
        "reference_target_width": args.reference_width,
        "low_target_width": args.low_width,
        "downsample_factor": downsample_factor,
        "super_resolution_mode": args.super_resolution_mode,
        "antialiasing": base_pipeline.antialiasing,
        "reference_filter_variance": base_pipeline.raster_filter_variance,
        "direct_filter_variance": base_pipeline.raster_filter_variance,
        "corrected_filter_variance": corrected_filter_variance,
        "opacity_cull_threshold": base_pipeline.opacity_cull_threshold,
        "views": rows,
        "summary": summary,
    }
    report_path = os.path.join(output_root, "psnr_report.json")
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=False)

    csv_path = os.path.join(output_root, "psnr_report.csv")
    fields = [
        "view",
        "reference_resolution",
        "low_resolution",
        "psnr_direct_sr",
        "psnr_corrected_sr",
        "gain_db",
        "reference_contributing",
        "direct_contributing",
        "corrected_contributing",
        "direct_coverage_loss_count",
        "corrected_coverage_loss_count",
        "corrected_subpixel_count",
        "direct_coverage_loss_rate",
        "corrected_coverage_loss_rate",
        "corrected_subpixel_rate",
        "diagnosis",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {
                "view": row["view"],
                "reference_resolution": "x".join(map(str, row["reference_resolution"])),
                "low_resolution": "x".join(map(str, row["low_resolution"])),
                "psnr_direct_sr": row["psnr_direct_sr"],
                "psnr_corrected_sr": row["psnr_corrected_sr"],
                "gain_db": row["gain_db"],
                **row["gaussian_stats"],
                "diagnosis": row["diagnosis"],
            }
            writer.writerow({field: flat.get(field, "") for field in fields})

    print(f"Report: {report_path}")
    print(f"Mean direct PSNR: {summary['psnr_direct_sr']:.4f} dB")
    print(f"Mean corrected PSNR: {summary['psnr_corrected_sr']:.4f} dB")
    print(f"Mean gain: {summary['gain_db']:+.4f} dB")
    print(f"Diagnosis: {summary['diagnosis']}")


if __name__ == "__main__":
    main()
