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


def write_markdown_report(path, scalar_report, sh_report, rows):
    scalar_model = scalar_report["model_path"]
    sh_model = sh_report["model_path"]
    baseline = rows[0]
    near_lossless = [
        row for row in rows
        if row["threshold"] > 0 and row["opacity_sh_psnr_change"] >= -0.01
    ]
    low_loss = [
        row for row in rows
        if row["threshold"] > 0 and row["opacity_sh_psnr_change"] >= -0.1
    ]

    with open(path, "w", encoding="utf-8") as report:
        report.write("# 原始 3DGS 与 Opacity-SH 阈值剔除对照\n\n")
        report.write("## 实验配置\n\n")
        report.write(f"- 原始模型：`{scalar_model}`\n")
        report.write(f"- Opacity-SH 模型：`{sh_model}`\n")
        report.write(f"- 训练迭代：{scalar_report['iteration']:,}\n")
        report.write(f"- 评测 split：`{scalar_report['split']}`；视角数：{baseline['view_count']}\n")
        report.write(f"- 原始高斯数：{baseline['scalar_model_total']:,}\n")
        report.write(f"- Opacity-SH 高斯数：{baseline['opacity_sh_model_total']:,}\n\n")

        report.write("## 对照结果\n\n")
        report.write(
            "| 阈值 | 原始 PSNR | 原始变化 | 原始候选减少 | 原始候选数 | "
            "SH PSNR | SH 变化 | SH 候选减少 | SH 候选数 |\n"
        )
        report.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            report.write(
                f"| {row['threshold']:g} | {row['scalar_psnr_gt']:.6f} | "
                f"{row['scalar_psnr_change']:+.6f} | "
                f"{100.0 * row['scalar_candidate_reduction_ratio']:.3f}% | "
                f"{row['scalar_render_candidates']:,.1f} | "
                f"{row['opacity_sh_psnr_gt']:.6f} | "
                f"{row['opacity_sh_psnr_change']:+.6f} | "
                f"{100.0 * row['opacity_sh_candidate_reduction_ratio']:.3f}% | "
                f"{row['opacity_sh_render_candidates']:,.1f} |\n"
            )

        report.write("\n## 场景内结论\n\n")
        report.write(
            f"- 无 opacity 剔除时，原始 PSNR 为 {baseline['scalar_psnr_gt']:.6f} dB，"
            f"Opacity-SH 为 {baseline['opacity_sh_psnr_gt']:.6f} dB，"
            f"差值为 {baseline['opacity_sh_minus_scalar_psnr']:+.6f} dB。\n"
        )
        if near_lossless:
            selected = near_lossless[-1]
            report.write(
                f"- 在 PSNR 损失不超过 0.01 dB 的测试点中，Opacity-SH 最大阈值为 "
                f"`{selected['threshold']:g}`，候选减少 "
                f"{100.0 * selected['opacity_sh_candidate_reduction_ratio']:.3f}%。\n"
            )
        if low_loss:
            selected = low_loss[-1]
            report.write(
                f"- 在 PSNR 损失不超过 0.1 dB 的测试点中，Opacity-SH 最大阈值为 "
                f"`{selected['threshold']:g}`，候选减少 "
                f"{100.0 * selected['opacity_sh_candidate_reduction_ratio']:.3f}%。\n"
            )
        report.write("- 阈值是否能跨场景通用，以多场景汇总报告中的最差场景结果为准。\n\n")

        report.write("## 输出文件\n\n")
        report.write("- `comparison.csv`：逐阈值对照表。\n")
        report.write("- `comparison.json`：结构化完整指标。\n")
        report.write("- `comparison_tradeoff.png`：PSNR 与候选减少趋势图。\n")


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
    write_markdown_report(
        os.path.join(output_dir, "RESULTS.md"),
        scalar_report,
        sh_report,
        rows,
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Compare scalar-opacity and opacity-SH threshold sweeps")
    parser.add_argument("--scalar_summary", required=True)
    parser.add_argument("--sh_summary", required=True)
    parser.add_argument("--output", required=True)
    compare(parser.parse_args())
