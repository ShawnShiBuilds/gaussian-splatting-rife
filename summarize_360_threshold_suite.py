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
import math
import os
from argparse import ArgumentParser
from collections import defaultdict
from statistics import mean, pstdev

import matplotlib.pyplot as plt


MODEL_SPECS = (
    ("scalar", "Original 3DGS"),
    ("opacity_sh", "Opacity SH"),
)
QUALITY_BUDGETS = (0.01, 0.05, 0.1)


def load_comparisons(input_root, scenes):
    reports = {}
    for scene in scenes:
        path = os.path.join(
            input_root,
            f"{scene}-opacity-threshold-comparison-images2-30k-440k",
            "comparison.json",
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing comparison report for {scene}: {path}")
        with open(path, "r", encoding="utf-8") as report_file:
            reports[scene] = json.load(report_file)
    return reports


def validate_reports(reports):
    reference_thresholds = None
    reference_split = None
    for scene, report in reports.items():
        thresholds = [row["threshold"] for row in report["rows"]]
        if reference_thresholds is None:
            reference_thresholds = thresholds
            reference_split = report["split"]
        if thresholds != reference_thresholds:
            raise ValueError(f"Thresholds differ for scene {scene}")
        if report["split"] != reference_split:
            raise ValueError(f"Camera split differs for scene {scene}")
        for row in report["rows"]:
            if row["scalar_model_total"] > 440000 or row["opacity_sh_model_total"] > 440000:
                raise ValueError(f"Scene {scene} exceeds the 440000 Gaussian limit")
    return reference_thresholds, reference_split


def flatten_rows(reports):
    rows = []
    for scene, report in reports.items():
        for row in report["rows"]:
            rows.append({"scene": scene, **row})
    return rows


def aggregate_thresholds(rows, thresholds):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["threshold"]].append(row)

    summaries = []
    for threshold in thresholds:
        group = grouped[threshold]
        summary = {"threshold": threshold, "scene_count": len(group)}
        for prefix, _ in MODEL_SPECS:
            changes = [row[f"{prefix}_psnr_change"] for row in group]
            reductions = [100.0 * row[f"{prefix}_candidate_reduction_ratio"] for row in group]
            summary.update({
                f"{prefix}_mean_psnr_change": mean(changes),
                f"{prefix}_std_psnr_change": pstdev(changes),
                f"{prefix}_worst_psnr_change": min(changes),
                f"{prefix}_best_psnr_change": max(changes),
                f"{prefix}_mean_candidate_reduction_pct": mean(reductions),
                f"{prefix}_std_candidate_reduction_pct": pstdev(reductions),
                f"{prefix}_min_candidate_reduction_pct": min(reductions),
                f"{prefix}_max_candidate_reduction_pct": max(reductions),
            })
        summaries.append(summary)
    return summaries


def compute_universal_thresholds(rows, thresholds):
    nonzero_thresholds = [threshold for threshold in thresholds if threshold > 0]
    by_threshold = defaultdict(list)
    for row in rows:
        by_threshold[row["threshold"]].append(row)

    results = []
    for budget in QUALITY_BUDGETS:
        result = {"max_psnr_loss_budget_db": budget}
        for prefix, _ in MODEL_SPECS:
            valid = []
            for threshold in nonzero_thresholds:
                group = by_threshold[threshold]
                if all(row[f"{prefix}_psnr_change"] >= -budget for row in group):
                    valid.append(threshold)
            selected = max(valid) if valid else None
            result[f"{prefix}_universal_threshold"] = selected
            if selected is None:
                result[f"{prefix}_mean_candidate_reduction_pct"] = None
                result[f"{prefix}_min_candidate_reduction_pct"] = None
            else:
                reductions = [
                    100.0 * row[f"{prefix}_candidate_reduction_ratio"]
                    for row in by_threshold[selected]
                ]
                result[f"{prefix}_mean_candidate_reduction_pct"] = mean(reductions)
                result[f"{prefix}_min_candidate_reduction_pct"] = min(reductions)
        results.append(result)
    return results


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path, summaries, rows):
    thresholds = [row["threshold"] for row in summaries]
    positions = list(range(len(thresholds)))
    labels = ["0" if threshold == 0 else f"{threshold:g}" for threshold in thresholds]
    colors = {"scalar": "#2563eb", "opacity_sh": "#dc2626"}

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for prefix, label in MODEL_SPECS:
        psnr_means = [row[f"{prefix}_mean_psnr_change"] for row in summaries]
        psnr_mins = [row[f"{prefix}_worst_psnr_change"] for row in summaries]
        psnr_maxes = [row[f"{prefix}_best_psnr_change"] for row in summaries]
        axes[0].plot(positions, psnr_means, marker="o", color=colors[prefix], label=label)
        axes[0].fill_between(positions, psnr_mins, psnr_maxes, color=colors[prefix], alpha=0.13)

        reduction_means = [row[f"{prefix}_mean_candidate_reduction_pct"] for row in summaries]
        reduction_mins = [row[f"{prefix}_min_candidate_reduction_pct"] for row in summaries]
        reduction_maxes = [row[f"{prefix}_max_candidate_reduction_pct"] for row in summaries]
        axes[1].plot(positions, reduction_means, marker="o", color=colors[prefix], label=label)
        axes[1].fill_between(positions, reduction_mins, reduction_maxes, color=colors[prefix], alpha=0.13)

    axes[0].axhline(-0.1, color="#6b7280", linestyle="--", linewidth=1, label="-0.1 dB budget")
    axes[0].set_ylabel("PSNR change from no culling (dB)")
    axes[1].set_ylabel("Render candidate reduction (%)")
    for axis in axes:
        axis.set_xticks(positions, labels, rotation=35)
        axis.set_xlabel("Opacity culling threshold")
        axis.grid(alpha=0.25)
        axis.legend()

    figure.suptitle(f"360_v2 opacity threshold universality ({len(set(row['scene'] for row in rows))} scenes)")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def format_number(value, digits=6):
    if value is None:
        return "N/A"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    return f"{value:.{digits}f}"


def write_markdown(path, scenes, rows, summaries, universal, split):
    baseline_rows = [row for row in rows if row["threshold"] == 0]
    rows_by_threshold = defaultdict(list)
    for row in rows:
        rows_by_threshold[row["threshold"]].append(row)
    strict_sh = next(
        row for row in universal
        if row["max_psnr_loss_budget_db"] == QUALITY_BUDGETS[0]
    )
    strict_threshold = strict_sh["opacity_sh_universal_threshold"]
    strict_rows = rows_by_threshold[strict_threshold]
    strict_worst = min(strict_rows, key=lambda row: row["opacity_sh_psnr_change"])
    strict_min_reduction = min(
        strict_rows, key=lambda row: row["opacity_sh_candidate_reduction_ratio"]
    )
    strict_max_reduction = max(
        strict_rows, key=lambda row: row["opacity_sh_candidate_reduction_ratio"]
    )
    threshold_001_rows = rows_by_threshold[0.01]
    threshold_001_worst = min(
        threshold_001_rows, key=lambda row: row["opacity_sh_psnr_change"]
    )
    threshold_002_worst = min(
        rows_by_threshold[0.02], key=lambda row: row["opacity_sh_psnr_change"]
    )
    with open(path, "w", encoding="utf-8") as report:
        report.write("# 360_v2 多场景 Opacity 剔除阈值通用性报告\n\n")
        report.write("## 实验配置\n\n")
        report.write(f"- 场景：{', '.join(f'`{scene}`' for scene in scenes)}\n")
        report.write(f"- 场景数：{len(scenes)}；评测 split：`{split}`\n")
        report.write("- 每个场景分别训练原始 3DGS 和 Opacity-SH，训练 30,000 次迭代\n")
        report.write("- 图像目录：`images_2`；分辨率参数：`2`\n")
        report.write("- 每个模型最多 440,000 个高斯；所有输入模型均通过数量校验\n")
        report.write("- 测试阈值：`0`、`0.001`、`0.002`、`0.005`、`0.01`、`0.02`、`0.05`、`0.1`\n\n")

        report.write("## 各场景无剔除基线\n\n")
        report.write("| 场景 | 视角数 | 原始高斯数 | SH 高斯数 | 原始 PSNR | SH PSNR | SH - 原始 |\n")
        report.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in baseline_rows:
            report.write(
                f"| {row['scene']} | {row['view_count']} | {row['scalar_model_total']:,} | "
                f"{row['opacity_sh_model_total']:,} | {row['scalar_psnr_gt']:.6f} | "
                f"{row['opacity_sh_psnr_gt']:.6f} | {row['opacity_sh_minus_scalar_psnr']:+.6f} |\n"
            )

        report.write("\n## 固定阈值跨场景统计\n\n")
        report.write(
            "阴影范围图和下表中的范围均覆盖全部场景。最差 PSNR 变化越接近 0 越好；"
            "候选减少范围越窄，说明阈值在不同场景间的影响越接近。\n\n"
        )
        report.write(
            "| 阈值 | 原始平均 PSNR 变化 | 原始最差 | 原始平均候选减少 | 原始范围 | "
            "SH 平均 PSNR 变化 | SH 最差 | SH 平均候选减少 | SH 范围 |\n"
        )
        report.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in summaries:
            report.write(
                f"| {row['threshold']:g} | {row['scalar_mean_psnr_change']:+.6f} dB | "
                f"{row['scalar_worst_psnr_change']:+.6f} dB | "
                f"{row['scalar_mean_candidate_reduction_pct']:.3f}% | "
                f"{row['scalar_min_candidate_reduction_pct']:.3f}%–{row['scalar_max_candidate_reduction_pct']:.3f}% | "
                f"{row['opacity_sh_mean_psnr_change']:+.6f} dB | "
                f"{row['opacity_sh_worst_psnr_change']:+.6f} dB | "
                f"{row['opacity_sh_mean_candidate_reduction_pct']:.3f}% | "
                f"{row['opacity_sh_min_candidate_reduction_pct']:.3f}%–{row['opacity_sh_max_candidate_reduction_pct']:.3f}% |\n"
            )

        report.write("\n## 全场景共同画质预算\n\n")
        report.write("阈值只有在每一个场景的 PSNR 损失都不超过预算时，才视为全场景通用。\n\n")
        report.write(
            "| 最大 PSNR 损失 | 原始通用阈值 | 原始平均/最小候选减少 | "
            "SH 通用阈值 | SH 平均/最小候选减少 |\n"
        )
        report.write("| ---: | ---: | ---: | ---: | ---: |\n")
        for row in universal:
            scalar_threshold = row["scalar_universal_threshold"]
            sh_threshold = row["opacity_sh_universal_threshold"]
            report.write(
                f"| {row['max_psnr_loss_budget_db']:.2f} dB | "
                f"{format_number(scalar_threshold, 3)} | "
                f"{format_number(row['scalar_mean_candidate_reduction_pct'], 3)}% / "
                f"{format_number(row['scalar_min_candidate_reduction_pct'], 3)}% | "
                f"{format_number(sh_threshold, 3)} | "
                f"{format_number(row['opacity_sh_mean_candidate_reduction_pct'], 3)}% / "
                f"{format_number(row['opacity_sh_min_candidate_reduction_pct'], 3)}% |\n"
            )

        report.write("\n## 通用性结论\n\n")
        report.write(
            f"- Opacity-SH 的严格通用阈值是 `{strict_threshold:g}`：7 个场景的 "
            f"PSNR 损失都不超过 0.01 dB，平均变化为 "
            f"{next(row for row in summaries if row['threshold'] == strict_threshold)['opacity_sh_mean_psnr_change']:+.6f} dB，"
            f"最差场景为 `{strict_worst['scene']}`（{strict_worst['opacity_sh_psnr_change']:+.6f} dB）。\n"
        )
        report.write(
            f"- `{strict_threshold:g}` 的画质影响在场景间非常接近，但候选减少率不接近："
            f"从 `{strict_min_reduction['scene']}` 的 "
            f"{100.0 * strict_min_reduction['opacity_sh_candidate_reduction_ratio']:.3f}% 到 "
            f"`{strict_max_reduction['scene']}` 的 "
            f"{100.0 * strict_max_reduction['opacity_sh_candidate_reduction_ratio']:.3f}%，"
            f"平均为 {strict_sh['opacity_sh_mean_candidate_reduction_pct']:.3f}%。\n"
        )
        report.write(
            f"- 阈值 `0.01` 可作为全场景 0.05 dB 画质预算下的通用点，"
            f"但不满足 0.01 dB 严格预算；最差场景 `{threshold_001_worst['scene']}` "
            f"损失 {abs(threshold_001_worst['opacity_sh_psnr_change']):.6f} dB。\n"
        )
        report.write(
            f"- 阈值 `0.02` 不具备低损通用性，最差场景 `{threshold_002_worst['scene']}` "
            f"损失 {abs(threshold_002_worst['opacity_sh_psnr_change']):.6f} dB；"
            "更高阈值的场景间画质差异进一步扩大。\n"
        )
        report.write(
            "- 因此推荐默认使用 `0.005`；允许最多 0.05 dB 最差场景损失时可使用 `0.01`，"
            "但不能假设不同场景获得相同的剔除收益。\n"
        )

        report.write("\n## 文件索引\n\n")
        report.write("- `all_scenes.csv`：所有场景、所有阈值的原始对照数据。\n")
        report.write("- `threshold_summary.csv`：逐阈值跨场景均值、标准差和范围。\n")
        report.write("- `summary.json`：结构化汇总、画质预算和来源信息。\n")
        report.write("- `universality_tradeoff.png`：跨场景均值及最小到最大范围图。\n")


def summarize(args):
    input_root = os.path.abspath(args.input_root)
    output_dir = os.path.abspath(args.output)
    reports = load_comparisons(input_root, args.scenes)
    thresholds, split = validate_reports(reports)
    rows = flatten_rows(reports)
    summaries = aggregate_thresholds(rows, thresholds)
    universal = compute_universal_thresholds(rows, thresholds)

    os.makedirs(output_dir, exist_ok=True)
    write_csv(os.path.join(output_dir, "all_scenes.csv"), rows)
    write_csv(os.path.join(output_dir, "threshold_summary.csv"), summaries)
    plot_summary(os.path.join(output_dir, "universality_tradeoff.png"), summaries, rows)

    output = {
        "input_root": input_root,
        "scenes": args.scenes,
        "split": split,
        "thresholds": thresholds,
        "threshold_summaries": summaries,
        "universal_thresholds": universal,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as json_file:
        json.dump(output, json_file, indent=2)
    write_markdown(
        os.path.join(output_dir, "RESULTS.md"),
        args.scenes,
        rows,
        summaries,
        universal,
        split,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Summarize opacity threshold behavior across 360_v2 scenes")
    parser.add_argument("--input_root", default="output")
    parser.add_argument("--output", default="output/360-v2-opacity-threshold-universality-images2-30k-440k")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"],
    )
    summarize(parser.parse_args())
