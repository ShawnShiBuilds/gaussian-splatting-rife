#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#

import csv
import json
import os
from argparse import ArgumentParser

import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim


def load_scene(model_params, namespace, model_path):
    dataset = model_params.extract(namespace)
    for name, default in vars(model_params).items():
        name = name.lstrip("_")
        if hasattr(dataset, name) and getattr(dataset, name) is None:
            setattr(dataset, name, default)
    dataset.model_path = os.path.abspath(model_path)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=namespace.iteration, shuffle=False)
    return dataset, gaussians, scene


def compare_views(namespace, model_params, pipeline):
    baseline_dataset, baseline, baseline_scene = load_scene(model_params, namespace, namespace.baseline_model)
    sh_dataset, opacity_sh, sh_scene = load_scene(model_params, namespace, namespace.opacity_sh_model)

    if baseline.uses_opacity_sh:
        raise ValueError("--baseline_model must contain a scalar-opacity 3DGS PLY")
    if not opacity_sh.uses_opacity_sh:
        raise ValueError("--opacity_sh_model must contain opacity_dc_*/opacity_rest_* PLY fields")

    baseline_views = baseline_scene.getTrainCameras() if namespace.split == "train" else baseline_scene.getTestCameras()
    sh_views = sh_scene.getTrainCameras() if namespace.split == "train" else sh_scene.getTestCameras()
    sh_views_by_name = {view.image_name: view for view in sh_views}
    common_views = [(view, sh_views_by_name[view.image_name]) for view in baseline_views if view.image_name in sh_views_by_name]
    if not common_views:
        raise ValueError(f"No common {namespace.split} camera names were found")

    output_dir = os.path.abspath(namespace.output)
    baseline_dir = os.path.join(output_dir, "baseline")
    opacity_sh_dir = os.path.join(output_dir, "opacity_sh")
    ground_truth_dir = os.path.join(output_dir, "ground_truth")
    comparison_dir = os.path.join(output_dir, "comparison")
    for directory in (baseline_dir, opacity_sh_dir, ground_truth_dir, comparison_dir):
        os.makedirs(directory, exist_ok=True)

    bg_color = [1, 1, 1] if baseline_dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    rows = []

    with torch.no_grad():
        for idx, (baseline_view, sh_view) in enumerate(tqdm(common_views, desc="Comparing models")):
            baseline_pkg = render(
                baseline_view, baseline, pipeline, background,
                use_trained_exp=baseline_dataset.train_test_exp,
            )
            sh_pkg = render(
                sh_view, opacity_sh, pipeline, background,
                use_trained_exp=sh_dataset.train_test_exp,
            )
            baseline_image = baseline_pkg["render"]
            sh_image = sh_pkg["render"]
            ground_truth = baseline_view.original_image[0:3, :, :].cuda()
            difference = torch.abs(baseline_image - sh_image)
            stem = f"{idx:05d}_{baseline_view.image_name}"
            torchvision.utils.save_image(baseline_image, os.path.join(baseline_dir, stem + ".png"))
            torchvision.utils.save_image(sh_image, os.path.join(opacity_sh_dir, stem + ".png"))
            torchvision.utils.save_image(ground_truth, os.path.join(ground_truth_dir, stem + ".png"))
            torchvision.utils.save_image(
                torch.cat((ground_truth, baseline_image, sh_image, difference), dim=2),
                os.path.join(comparison_dir, stem + ".png"),
            )

            baseline_counts = baseline_pkg["gaussian_counts"]
            sh_counts = sh_pkg["gaussian_counts"]
            rows.append({
                "view": baseline_view.image_name,
                "baseline_total": baseline_counts["total"],
                "baseline_frustum_visible": baseline_counts["frustum_visible"],
                "baseline_candidates": baseline_counts["render_candidates"],
                "baseline_rasterized": baseline_counts["rasterized"],
                "sh_total": sh_counts["total"],
                "sh_frustum_visible": sh_counts["frustum_visible"],
                "sh_opacity_culled": sh_counts["opacity_culled_in_frustum"],
                "sh_opacity_cull_ratio": sh_counts["opacity_culled_in_frustum"] / max(1, sh_counts["frustum_visible"]),
                "sh_candidates": sh_counts["render_candidates"],
                "sh_rasterized": sh_counts["rasterized"],
                "cross_model_candidate_difference": baseline_counts["render_candidates"] - sh_counts["render_candidates"],
                "cross_model_candidate_difference_ratio": 1.0 - sh_counts["render_candidates"] / max(1, baseline_counts["render_candidates"]),
                "baseline_psnr_gt": psnr(baseline_image, ground_truth).mean().item(),
                "sh_psnr_gt": psnr(sh_image, ground_truth).mean().item(),
                "sh_minus_baseline_psnr_gt": (
                    psnr(sh_image, ground_truth).mean() - psnr(baseline_image, ground_truth).mean()
                ).item(),
                "baseline_vs_sh_psnr": psnr(baseline_image, sh_image).mean().item(),
                "baseline_vs_sh_ssim": ssim(baseline_image, sh_image).item(),
            })

    fields = list(rows[0].keys())
    with open(os.path.join(output_dir, "per_view.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    numeric_fields = fields[1:]
    mean = {key: sum(row[key] for row in rows) / len(rows) for key in numeric_fields}
    summary = {
        "baseline_model": os.path.abspath(namespace.baseline_model),
        "opacity_sh_model": os.path.abspath(namespace.opacity_sh_model),
        "split": namespace.split,
        "opacity_cull_threshold": pipeline.opacity_cull_threshold,
        "view_count": len(rows),
        "gaussian_count_stages": {
            "baseline": {
                "model_total": int(rows[0]["baseline_total"]),
                "mean_after_frustum_culling": mean["baseline_frustum_visible"],
                "mean_render_candidates": mean["baseline_candidates"],
            },
            "opacity_sh": {
                "model_total": int(rows[0]["sh_total"]),
                "mean_after_frustum_culling": mean["sh_frustum_visible"],
                "mean_culled_by_opacity_sh": mean["sh_opacity_culled"],
                "mean_after_opacity_sh_culling": mean["sh_candidates"],
                "mean_opacity_sh_cull_ratio": mean["sh_opacity_cull_ratio"],
            },
        },
        "psnr_gt": {
            "baseline_mean": mean["baseline_psnr_gt"],
            "opacity_sh_mean": mean["sh_psnr_gt"],
            "opacity_sh_minus_baseline": mean["sh_minus_baseline_psnr_gt"],
        },
        "mean": mean,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Compare scalar-opacity 3DGS and opacity-SH models on identical cameras")
    model = ModelParams(parser, sentinel=True)
    pipeline_group = PipelineParams(parser)
    parser.add_argument("--baseline_model", required=True)
    parser.add_argument("--opacity_sh_model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    safe_state(args.quiet)

    compare_views(args, model, pipeline_group.extract(args))
