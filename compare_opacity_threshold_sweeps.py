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


def load_report(path):
    with open(path, "r", encoding="utf-8") as report_file:
        return json.load(report_file)


def summaries_by_threshold(report):
    return {row["threshold"]: row for row in report["summaries"]}


def compare(args):
    scalar_report = load_report(args.scalar_summary)
    sh_report = load_report(args.sh_summary)
    scalar_rows = summaries_by_threshold(scalar_report)
    sh_rows = summaries_by_threshold(sh_report)

    if set(scalar_rows) != set(sh_rows):
        raise ValueError("Scalar-opacity and opacity-SH reports use different thresholds")
    if scalar_report["split"] != sh_report["split"]:
        raise ValueError("Reports use different camera splits")

    rows = []
    for threshold in sorted(scalar_rows):
        scalar = scalar_rows[threshold]
        opacity_sh = sh_rows[threshold]
        if scalar["view_count"] != opacity_sh["view_count"]:
            raise ValueError(f"Reports use different view counts at threshold {threshold:g}")
        rows.append({
            "threshold": threshold,
            "view_count": scalar["view_count"],
            "scalar_model_total": scalar["model_total"],
            "opacity_sh_model_total": opacity_sh["model_total"],
            "scalar_psnr_gt": scalar["mean_psnr_gt"],
            "opacity_sh_psnr_gt": opacity_sh["mean_psnr_gt"],
            "opacity_sh_minus_scalar_psnr": opacity_sh["mean_psnr_gt"] - scalar["mean_psnr_gt"],
            "scalar_psnr_change": scalar["psnr_gt_change_from_no_culling"],
            "opacity_sh_psnr_change": opacity_sh["psnr_gt_change_from_no_culling"],
            "scalar_ssim_gt": scalar["mean_ssim_gt"],
            "opacity_sh_ssim_gt": opacity_sh["mean_ssim_gt"],
            "scalar_frustum_visible": scalar["mean_frustum_visible"],
            "opacity_sh_frustum_visible": opacity_sh["mean_frustum_visible"],
            "scalar_opacity_culled": scalar["mean_opacity_culled_in_frustum"],
            "opacity_sh_opacity_culled": opacity_sh["mean_opacity_culled_in_frustum"],
            "scalar_render_candidates": scalar["mean_render_candidates"],
            "opacity_sh_render_candidates": opacity_sh["mean_render_candidates"],
            "scalar_candidate_reduction_ratio": scalar["candidate_reduction_ratio_from_no_culling"],
            "opacity_sh_candidate_reduction_ratio": opacity_sh["candidate_reduction_ratio_from_no_culling"],
            "scalar_rasterized": scalar["mean_rasterized"],
            "opacity_sh_rasterized": opacity_sh["mean_rasterized"],
        })

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    comparison = {
        "scalar_summary": os.path.abspath(args.scalar_summary),
        "opacity_sh_summary": os.path.abspath(args.sh_summary),
        "split": scalar_report["split"],
        "rows": rows,
    }
    with open(os.path.join(output_dir, "comparison.json"), "w", encoding="utf-8") as json_file:
        json.dump(comparison, json_file, indent=2)

    labels = ["0" if row["threshold"] == 0 else f'{row["threshold"]:g}' for row in rows]
    positions = list(range(len(rows)))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(positions, [row["scalar_psnr_change"] for row in rows], marker="o", label="3DGS scalar opacity")
    axes[0].plot(positions, [row["opacity_sh_psnr_change"] for row in rows], marker="o", label="Opacity SH")
    axes[0].set_xticks(positions, labels, rotation=35)
    axes[0].set_xlabel("Opacity culling threshold")
    axes[0].set_ylabel("PSNR change from no culling (dB)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        positions,
        [100.0 * row["scalar_candidate_reduction_ratio"] for row in rows],
        marker="o",
        label="3DGS scalar opacity",
    )
    axes[1].plot(
        positions,
        [100.0 * row["opacity_sh_candidate_reduction_ratio"] for row in rows],
        marker="o",
        label="Opacity SH",
    )
    axes[1].set_xticks(positions, labels, rotation=35)
    axes[1].set_xlabel("Opacity culling threshold")
    axes[1].set_ylabel("Render candidate reduction (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "comparison_tradeoff.png"), dpi=180)
    plt.close(figure)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Compare scalar-opacity and opacity-SH threshold sweeps")
    parser.add_argument("--scalar_summary", required=True)
    parser.add_argument("--sh_summary", required=True)
    parser.add_argument("--output", required=True)
    compare(parser.parse_args())
