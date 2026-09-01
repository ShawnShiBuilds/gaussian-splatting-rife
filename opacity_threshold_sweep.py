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

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim


def load_model(model_params, args):
    dataset = model_params.extract(args)
    for name, default in vars(model_params).items():
        name = name.lstrip("_")
        if hasattr(dataset, name) and getattr(dataset, name) is None:
            setattr(dataset, name, default)
    dataset.model_path = os.path.abspath(args.model_path)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    return dataset, gaussians, scene


def tensor_to_image(tensor):
    array = tensor.detach().clamp(0.0, 1.0).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)


def save_labeled_montage(path, ground_truth, renders, thresholds):
    panels = [tensor_to_image(ground_truth)] + [tensor_to_image(image) for image in renders]
    labels = ["Ground truth"] + ["No culling" if value == 0 else f"Threshold {value:g}" for value in thresholds]
    width, height = panels[0].size
    label_height = 34
    canvas = Image.new("RGB", (width * len(panels), height + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        left = index * width
        canvas.paste(panel, (left, label_height))
        draw.text((left + 8, 9), label, fill="black")
    canvas.save(path)


def write_chart(path, summaries):
    labels = ["0" if row["threshold"] == 0 else f'{row["threshold"]:g}' for row in summaries]
    positions = list(range(len(labels)))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(positions, [row["mean_psnr_gt"] for row in summaries], marker="o", label="PSNR vs. GT")
    axes[0].set_xticks(positions, labels, rotation=35)
    axes[0].set_xlabel("Opacity culling threshold")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(positions, [row["mean_render_candidates"] for row in summaries], marker="o", color="#167d55")
    axes[1].set_xticks(positions, labels, rotation=35)
    axes[1].set_xlabel("Opacity culling threshold")
    axes[1].set_ylabel("Mean render candidates")
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def evaluate(args, model_params, pipeline):
    dataset, gaussians, scene = load_model(model_params, args)
    opacity_representation = "opacity_sh" if gaussians.uses_opacity_sh else "scalar_opacity"
    views = scene.getTrainCameras() if args.split == "train" else scene.getTestCameras()
    if not views:
        raise ValueError(f"No cameras found for split {args.split!r}")
    if args.max_views > 0:
        views = views[:args.max_views]

    thresholds = sorted(set(args.thresholds))
    if not thresholds:
        raise ValueError("At least one threshold is required")
    if thresholds[0] < 0 or thresholds[-1] > 1:
        raise ValueError("Thresholds must lie in [0, 1]")
    if args.representative_views < 0:
        raise ValueError("representative_views cannot be negative")
    if 0.0 not in thresholds:
        thresholds.insert(0, 0.0)

    output_dir = os.path.abspath(args.output)
    montage_dir = os.path.join(output_dir, "representative_views")
    os.makedirs(montage_dir, exist_ok=True)
    background = torch.tensor(
        [1, 1, 1] if dataset.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )
    rows = []

    with torch.no_grad():
        for view in tqdm(views, desc="Sweeping opacity thresholds"):
            ground_truth = view.original_image[0:3, :, :].cuda()
            reference_package = render(
                view,
                gaussians,
                pipeline,
                background,
                use_trained_exp=dataset.train_test_exp,
                opacity_cull_threshold=0.0,
            )
            reference = reference_package["render"]
            for threshold in thresholds:
                if threshold == 0.0:
                    package = reference_package
                else:
                    package = render(
                        view,
                        gaussians,
                        pipeline,
                        background,
                        use_trained_exp=dataset.train_test_exp,
                        opacity_cull_threshold=threshold,
                    )
                image = package["render"]
                counts = package["gaussian_counts"]
                rows.append({
                    "view": view.image_name,
                    "opacity_representation": opacity_representation,
                    "threshold": threshold,
                    "psnr_gt": psnr(image, ground_truth).mean().item(),
                    "ssim_gt": ssim(image, ground_truth).item(),
                    "psnr_vs_no_culling": float("inf") if threshold == 0 else psnr(image, reference).mean().item(),
                    "ssim_vs_no_culling": 1.0 if threshold == 0 else ssim(image, reference).item(),
                    "total": counts["total"],
                    "frustum_visible": counts["frustum_visible"],
                    "opacity_culled_in_frustum": counts["opacity_culled_in_frustum"],
                    "opacity_cull_ratio": counts["opacity_culled_in_frustum"] / max(1, counts["frustum_visible"]),
                    "render_candidates": counts["render_candidates"],
                    "rasterized": counts["rasterized"],
                })

    fields = list(rows[0].keys())
    with open(os.path.join(output_dir, "per_view.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    for threshold in thresholds:
        selected = [row for row in rows if row["threshold"] == threshold]
        summaries.append({
            "threshold": threshold,
            "view_count": len(selected),
            "model_total": int(selected[0]["total"]),
            "mean_psnr_gt": sum(row["psnr_gt"] for row in selected) / len(selected),
            "mean_ssim_gt": sum(row["ssim_gt"] for row in selected) / len(selected),
            "mean_psnr_vs_no_culling": None if threshold == 0 else sum(row["psnr_vs_no_culling"] for row in selected) / len(selected),
            "mean_ssim_vs_no_culling": sum(row["ssim_vs_no_culling"] for row in selected) / len(selected),
            "mean_frustum_visible": sum(row["frustum_visible"] for row in selected) / len(selected),
            "mean_opacity_culled_in_frustum": sum(row["opacity_culled_in_frustum"] for row in selected) / len(selected),
            "mean_opacity_cull_ratio": sum(row["opacity_cull_ratio"] for row in selected) / len(selected),
            "mean_render_candidates": sum(row["render_candidates"] for row in selected) / len(selected),
            "mean_rasterized": sum(row["rasterized"] for row in selected) / len(selected),
        })

    reference_summary = summaries[0]
    for summary in summaries:
        summary["psnr_gt_change_from_no_culling"] = summary["mean_psnr_gt"] - reference_summary["mean_psnr_gt"]
        summary["ssim_gt_change_from_no_culling"] = summary["mean_ssim_gt"] - reference_summary["mean_ssim_gt"]
        summary["candidate_reduction_from_no_culling"] = (
            reference_summary["mean_render_candidates"] - summary["mean_render_candidates"]
        )
        summary["candidate_reduction_ratio_from_no_culling"] = (
            1.0 - summary["mean_render_candidates"] / reference_summary["mean_render_candidates"]
        )

    report = {
        "model_path": os.path.abspath(args.model_path),
        "opacity_representation": opacity_representation,
        "iteration": scene.loaded_iter,
        "split": args.split,
        "thresholds": thresholds,
        "summaries": summaries,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as summary_file:
        json.dump(report, summary_file, indent=2)
    write_chart(os.path.join(output_dir, "threshold_tradeoff.png"), summaries)

    max_threshold = thresholds[-1]
    max_rows = [row for row in rows if row["threshold"] == max_threshold]
    worst_rows = sorted(max_rows, key=lambda row: row["psnr_vs_no_culling"])[:args.representative_views]
    views_by_name = {view.image_name: view for view in views}
    with torch.no_grad():
        for index, row in enumerate(worst_rows):
            view = views_by_name[row["view"]]
            ground_truth = view.original_image[0:3, :, :].cuda()
            rendered = [
                render(
                    view,
                    gaussians,
                    pipeline,
                    background,
                    use_trained_exp=dataset.train_test_exp,
                    opacity_cull_threshold=threshold,
                )["render"]
                for threshold in thresholds
            ]
            stem = os.path.splitext(os.path.basename(view.image_name))[0]
            save_labeled_montage(
                os.path.join(montage_dir, f"{index:02d}_{stem}.png"),
                ground_truth,
                rendered,
                thresholds,
            )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Measure opacity culling threshold quality/count tradeoffs")
    model = ModelParams(parser, sentinel=True)
    pipeline_group = PipelineParams(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
    )
    parser.add_argument("--representative_views", type=int, default=3)
    parser.add_argument("--max_views", type=int, default=0, help="Limit views for smoke tests; 0 uses all views")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    safe_state(args.quiet)
    evaluate(args, model, pipeline_group.extract(args))
