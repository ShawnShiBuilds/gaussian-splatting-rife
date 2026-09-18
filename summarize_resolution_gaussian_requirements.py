"""Summarize Gaussian-count requirements across evaluation resolutions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENES = ("bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump")
IMAGE_SETS = ("images_2", "images_4")
RESOLUTIONS = ("540p", "720p", "1080p", "1440p", "2160p")
METRICS = (
    ("psnr", "PSNR", "higher"),
    ("ssim", "SSIM", "higher"),
    ("lpips_vgg", "LPIPS", "lower"),
)
THRESHOLDS = (0.95, 0.98, 0.99)
ACCEPTED_TRAINING_STATUSES = frozenset({"SUCCESS", "UNDERFILLED"})
RESOLUTION_COLORS = {
    "540p": "#1f77b4",
    "720p": "#2ca02c",
    "1080p": "#ff7f0e",
    "1440p": "#9467bd",
    "2160p": "#d62728",
}


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolution_order(resolution: str) -> int:
    return RESOLUTIONS.index(resolution)


def collect_observations(result_root: Path) -> list[dict]:
    observations: list[dict] = []
    errors: list[str] = []
    observed_training_statuses: set[str] = set()

    for scene in SCENES:
        for image_set in IMAGE_SETS:
            model_parent = result_root / scene / image_set
            if not model_parent.is_dir():
                errors.append(f"missing directory: {model_parent}")
                continue
            budget_dirs = sorted(
                model_parent.glob("g*"), key=lambda path: int(path.name[1:])
            )
            if len(budget_dirs) != 5:
                errors.append(
                    f"expected 5 budgets in {model_parent}, found {len(budget_dirs)}"
                )

            for budget_dir in budget_dirs:
                manifest_path = budget_dir / "run_manifest.json"
                if not manifest_path.is_file():
                    errors.append(f"missing manifest: {manifest_path}")
                    continue
                manifest = _read_json(manifest_path)
                observed_training_statuses.add(manifest.get("status", ""))
                if manifest.get("status") not in ACCEPTED_TRAINING_STATUSES:
                    errors.append(f"non-success training manifest: {manifest_path}")

                for resolution in RESOLUTIONS:
                    evaluation_dir = (
                        budget_dir / "matrix" / resolution / "ours_30000"
                    )
                    metrics_path = evaluation_dir / "metrics.json"
                    status_path = evaluation_dir / "status.json"
                    if not metrics_path.is_file():
                        errors.append(f"missing metrics: {metrics_path}")
                        continue
                    if status_path.is_file():
                        status = _read_json(status_path)
                        if status.get("status") != "SUCCESS":
                            errors.append(f"non-success evaluation: {status_path}")

                    metrics = _read_json(metrics_path)
                    observations.append(
                        {
                            "scene": scene,
                            "train_image_set": image_set,
                            "train_width": int(manifest["train_width"]),
                            "train_height": int(manifest["train_height"]),
                            "gaussian_budget": int(manifest["gaussian_budget"]),
                            "gaussian_count": int(manifest["gaussian_count"]),
                            "budget_utilization": float(
                                manifest["budget_utilization"]
                            ),
                            "training_status": manifest["status"],
                            "eval_resolution": resolution,
                            "num_views": int(metrics["num_views"]),
                            "psnr": float(metrics["psnr"]),
                            "ssim": float(metrics["ssim"]),
                            "lpips_vgg": float(metrics["lpips_vgg"]),
                        }
                    )

    expected_count = len(SCENES) * len(IMAGE_SETS) * 5 * len(RESOLUTIONS)
    if errors:
        raise RuntimeError(
            "Result matrix validation failed:\n- " + "\n- ".join(errors)
        )
    if len(observations) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} observations, collected {len(observations)}"
        )
    unexpected_statuses = sorted(
        observed_training_statuses - ACCEPTED_TRAINING_STATUSES
    )
    if unexpected_statuses:
        raise RuntimeError(
            f"Unexpected training statuses: {', '.join(unexpected_statuses)}"
        )
    return observations


def aggregate_by_scene(observations: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, int], dict] = {}
    for row in observations:
        key = (row["scene"], row["train_image_set"], row["eval_resolution"], row["gaussian_budget"])
        if key in grouped:
            raise RuntimeError(f"duplicate observation: {key}")
        grouped[key] = row
    return [
        grouped[key]
        for key in sorted(
            grouped, key=lambda item: (item[0], item[1], resolution_order(item[2]), item[3])
        )
    ]


def aggregate_observations(observations: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for row in observations:
        groups[
            (row["train_image_set"], row["eval_resolution"], row["gaussian_budget"])
        ].append(row)

    aggregate = []
    for key in sorted(
        groups,
        key=lambda item: (item[0], resolution_order(item[1]), item[2]),
    ):
        values = groups[key]
        aggregate.append(
            {
                "train_image_set": key[0],
                "eval_resolution": key[1],
                "gaussian_budget": key[2],
                "gaussian_count_mean": sum(
                    item["gaussian_count"] for item in values
                ) / len(values),
                "scene_count": len(values),
                "psnr_mean": sum(item["psnr"] for item in values) / len(values),
                "ssim_mean": sum(item["ssim"] for item in values) / len(values),
                "lpips_vgg_mean": sum(
                    item["lpips_vgg"] for item in values
                ) / len(values),
            }
        )
    return aggregate


def build_marginal_gains(aggregate: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in aggregate:
        grouped[(row["train_image_set"], row["eval_resolution"])].append(row)

    rows = []
    for (image_set, resolution), values in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], resolution_order(item[0][1])),
    ):
        values.sort(key=lambda row: row["gaussian_budget"])
        for lower, upper in zip(values, values[1:]):
            rows.append(
                {
                    "train_image_set": image_set,
                    "eval_resolution": resolution,
                    "from_budget": lower["gaussian_budget"],
                    "to_budget": upper["gaussian_budget"],
                    "gaussian_count_change_mean": (
                        upper["gaussian_count_mean"]
                        - lower["gaussian_count_mean"]
                    ),
                    "delta_psnr": upper["psnr_mean"] - lower["psnr_mean"],
                    "delta_ssim": upper["ssim_mean"] - lower["ssim_mean"],
                    "delta_lpips_vgg": upper["lpips_vgg_mean"]
                    - lower["lpips_vgg_mean"],
                }
            )
    return rows


def build_requirements(aggregate: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in aggregate:
        grouped[(row["train_image_set"], row["eval_resolution"])].append(row)

    requirements: list[dict] = []
    combined: list[dict] = []
    for (image_set, resolution), values in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], resolution_order(item[0][1])),
    ):
        values.sort(key=lambda row: row["gaussian_budget"])
        metric_rows = [
            {
                **row,
                "psnr": row["psnr_mean"],
                "ssim": row["ssim_mean"],
                "lpips_vgg": row["lpips_vgg_mean"],
            }
            for row in values
        ]
        for field, label, direction in METRICS:
            raw_values = [row[field] for row in metric_rows]
            worst = min(raw_values) if direction == "higher" else max(raw_values)
            best = max(raw_values) if direction == "higher" else min(raw_values)
            span = best - worst if direction == "higher" else worst - best

            for threshold in THRESHOLDS:
                selected = metric_rows[-1]
                for row in metric_rows:
                    gain = (
                        row[field] - worst
                        if direction == "higher"
                        else worst - row[field]
                    )
                    fraction = gain / span if abs(span) > 1e-12 else 1.0
                    if fraction >= threshold:
                        selected = row
                        break
                requirements.append(
                    {
                        "train_image_set": image_set,
                        "eval_resolution": resolution,
                        "metric": label,
                        "threshold": threshold,
                        "selected_budget": selected["gaussian_budget"],
                        "selected_gaussian_count_mean": selected[
                            "gaussian_count_mean"
                        ],
                        "selected_metric_mean": selected[field],
                        "worst_metric_mean": worst,
                        "best_metric_mean": best,
                    }
                )

        for threshold in THRESHOLDS:
            metric_budgets = [
                row["selected_budget"]
                for row in requirements
                if row["train_image_set"] == image_set
                and row["eval_resolution"] == resolution
                and row["threshold"] == threshold
            ]
            selected_budget = max(metric_budgets)
            budget_by_metric = {
                row["metric"]: row["selected_budget"]
                for row in requirements
                if row["train_image_set"] == image_set
                and row["eval_resolution"] == resolution
                and row["threshold"] == threshold
            }
            representative = next(
                row for row in values if row["gaussian_budget"] == selected_budget
            )
            combined.append(
                {
                    "train_image_set": image_set,
                    "eval_resolution": resolution,
                    "threshold": threshold,
                    "PSNR_budget": budget_by_metric["PSNR"],
                    "SSIM_budget": budget_by_metric["SSIM"],
                    "LPIPS_budget": budget_by_metric["LPIPS"],
                    "selected_budget": selected_budget,
                    "selected_gaussian_count_mean": representative[
                        "gaussian_count_mean"
                    ],
                }
            )
    return requirements, combined


def plot_trends(aggregate: list[dict], output_path: Path) -> None:
    figure, axes = plt.subplots(
        nrows=3,
        ncols=len(IMAGE_SETS),
        figsize=(14, 13),
        sharex=True,
        constrained_layout=True,
    )

    for column, image_set in enumerate(IMAGE_SETS):
        for row_index, (field, label, _) in enumerate(METRICS):
            aggregate_field = f"{field}_mean"
            axis = axes[row_index, column]
            for resolution in RESOLUTIONS:
                values = [
                    item
                    for item in aggregate
                    if item["train_image_set"] == image_set
                    and item["eval_resolution"] == resolution
                ]
                values.sort(key=lambda item: item["gaussian_budget"])
                axis.plot(
                    [item["gaussian_count_mean"] / 1_000_000 for item in values],
                    [item[aggregate_field] for item in values],
                    marker="o",
                    linewidth=1.8,
                    markersize=4.5,
                    label=resolution,
                    color=RESOLUTION_COLORS[resolution],
                )
            axis.set_xscale("log")
            axis.set_xticks((0.5, 1, 2, 5, 10))
            axis.get_xaxis().set_major_formatter(
                plt.FuncFormatter(lambda value, _: f"{value:g}")
            )
            axis.grid(True, alpha=0.25)
            if column == 0:
                axis.set_ylabel(label)
            if row_index == 0:
                axis.set_title(image_set)
            if row_index == len(METRICS) - 1:
                axis.set_xlabel("Actual Gaussian count (millions, log scale)")
            if row_index == 0 and column == 0:
                axis.legend(title="Evaluation height", frameon=False, ncols=2)

    figure.suptitle("Mip-NeRF 360 7-scene means by Gaussian count", fontsize=15)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def build_report(
    observations: list[dict],
    marginal: list[dict],
    combined: list[dict],
) -> str:
    training_status_counts: dict[str, int] = defaultdict(int)
    for row in observations:
        if row["eval_resolution"] == RESOLUTIONS[0]:
            training_status_counts[row["training_status"]] += 1

    underfilled = sorted(
        {
            (
                row["scene"],
                row["train_image_set"],
                row["gaussian_budget"],
                row["gaussian_count"],
                row["budget_utilization"],
            )
            for row in observations
            if row["budget_utilization"] < 0.95
        },
        key=lambda item: (item[0], item[1], item[2]),
    )

    lines = [
        "# 不同分辨率对高斯球数量的需求",
        "",
        "本报告汇总 7 个 Mip-NeRF 360 场景、2 个训练图像集、5 个预算、5 个评测高度的全部已有测试视角指标。PSNR/SSIM 越高越好，LPIPS 越低越好。",
        "",
        "## 口径",
        "",
        "- 训练图像集：`images_2` 与 `images_4` 是训练输入分辨率维度。",
        "- 评测高度：540p、720p、1080p、1440p、2160p 是渲染和 GT 对比分辨率维度。",
        "- 高斯球数使用训练 manifest 的最终 `gaussian_count`；表中实际数量为 7 场景均值。",
        "- 聚合指标为 7 个场景测试视角均值的算术平均。不同评测分辨率的指标含尺度效应，绝对值不宜直接横向比较；跨分辨率结论以同一分辨率内的预算变化为主。",
        "",
        "## 覆盖与预算填充",
        "",
        f"- 有效观测：{len(observations)} 条；评测状态均为 SUCCESS，训练状态为 SUCCESS 或已有最终模型的 UNDERFILLED。",
        f"- 训练 manifest 状态：{training_status_counts.get('SUCCESS', 0)} 个 SUCCESS，{training_status_counts.get('UNDERFILLED', 0)} 个 UNDERFILLED。",
        f"- 场景：{', '.join(SCENES)}。",
        f"- 预算利用率低于 95% 的模型：{len(underfilled)} 个；5M/10M 结论按实际数量解释。",
        "",
    ]

    if underfilled:
        lines.extend(
            [
                "| 场景 | 训练集 | 预算 | 实际数量 | 利用率 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for scene, image_set, budget, count, utilization in underfilled:
            lines.append(
                f"| {scene} | {image_set} | {budget:,} | {count:,} | "
                f"{utilization:.2%} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 98% 相对增益需求",
            "",
            "需求定义为：在 500K 到可达最优的相对指标增益中，达到 98% 的最小预算。综合推荐取三个指标各自需求中的最大预算，偏保守。",
            "",
            "| 训练集 | 评测 | PSNR | SSIM | LPIPS | 综合推荐 | 实际数量均值 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in combined:
        if row["threshold"] != 0.98:
            continue
        lines.append(
            f"| {row['train_image_set']} | {row['eval_resolution']} | "
            f"{row['PSNR_budget'] / 1_000_000:g}M | "
            f"{row['SSIM_budget'] / 1_000_000:g}M | "
            f"{row['LPIPS_budget'] / 1_000_000:g}M | "
            f"{row['selected_budget'] / 1_000_000:g}M | "
            f"{row['selected_gaussian_count_mean'] / 1_000_000:.2f}M |"
        )
    lines.append("")

    lines.extend(
        [
            "## 1080p 相邻预算边际变化",
            "",
            "完整 540p 到 2160p 结果见 `marginal_gains.csv`。",
            "",
            "| 训练集 | 预算变化 | ΔPSNR | ΔSSIM | ΔLPIPS |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in marginal:
        if row["eval_resolution"] != "1080p":
            continue
        lines.append(
            f"| {row['train_image_set']} | "
            f"{row['from_budget'] / 1_000_000:g}M→{row['to_budget'] / 1_000_000:g}M | "
            f"{row['delta_psnr']:+.3f} dB | {row['delta_ssim']:+.5f} | "
            f"{row['delta_lpips_vgg']:+.5f} |"
        )
    lines.append("")

    final_gains = [
        row["delta_psnr"]
        for row in marginal
        if row["from_budget"] == 5_000_000 and row["to_budget"] == 10_000_000
    ]
    first_1080p_gains = [
        row["delta_psnr"]
        for row in marginal
        if row["eval_resolution"] == "1080p"
        and row["from_budget"] == 500_000
        and row["to_budget"] == 1_000_000
    ]
    second_1080p_gains = [
        row["delta_psnr"]
        for row in marginal
        if row["eval_resolution"] == "1080p"
        and row["from_budget"] == 1_000_000
        and row["to_budget"] == 2_000_000
    ]
    total_1080p_gains = [
        first + second
        for first, second in zip(first_1080p_gains, second_1080p_gains)
    ]
    lines.extend(
        [
            "## 主要结论",
            "",
            f"- 1080p 下 500K→2M 的平均 PSNR 边际增益合计为 {min(total_1080p_gains):+.3f} 到 {max(total_1080p_gains):+.3f} dB，是主要收益区间；5M→10M 的平均增益为 {min(final_gains):+.3f} 到 {max(final_gains):+.3f} dB，收益明显收敛，且可能因训练随机性和预算未填满接近零或为负。",
            "- 若以 98% 相对增益为标准，PSNR 需求通常低于感知指标需求；SSIM 与 LPIPS 往往更依赖高斯数量，因此综合推荐更接近感知指标需求。",
            "- `images_4` 训练输入像素更多，但相同预算下不会自动带来更高测试指标；预算不足时更高训练分辨率会增加拟合压力。应把训练分辨率和预算作为一个联动变量评估。",
            "- 540p/720p 下高预算的绝对指标优势较小；1080p 及以上时高斯数量更容易成为瓶颈。逐场景差异见 `observations.csv`。",
            "",
            "## 文件",
            "",
            "- `observations.csv` / `scene_aggregates.csv`：350 条逐场景观测。",
            "- `aggregate.csv`：训练集 × 评测高度 × 预算的 7 场景均值。",
            "- `marginal_gains.csv`：相邻预算边际变化。",
            "- `requirements.csv` / `requirements_combined.csv`：95%/98%/99% 相对增益需求。",
            "- `gaussian_resolution_trends.png`：实际高斯数量为 X 轴的趋势图。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results/360_v2_matrix_7scene_seed0_noaa"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_outputs/resolution_gaussian_requirements"),
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    observations = collect_observations(args.result_root)
    scene_aggregates = aggregate_by_scene(observations)
    aggregate = aggregate_observations(observations)
    marginal = build_marginal_gains(aggregate)
    requirements, combined = build_requirements(aggregate)

    observation_fields = [
        "scene",
        "train_image_set",
        "train_width",
        "train_height",
        "gaussian_budget",
        "gaussian_count",
        "budget_utilization",
        "training_status",
        "eval_resolution",
        "num_views",
        "psnr",
        "ssim",
        "lpips_vgg",
    ]
    aggregate_fields = [
        "train_image_set",
        "eval_resolution",
        "gaussian_budget",
        "gaussian_count_mean",
        "scene_count",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    marginal_fields = [
        "train_image_set",
        "eval_resolution",
        "from_budget",
        "to_budget",
        "gaussian_count_change_mean",
        "delta_psnr",
        "delta_ssim",
        "delta_lpips_vgg",
    ]
    requirement_fields = [
        "train_image_set",
        "eval_resolution",
        "metric",
        "threshold",
        "selected_budget",
        "selected_gaussian_count_mean",
        "selected_metric_mean",
        "worst_metric_mean",
        "best_metric_mean",
    ]
    combined_fields = [
        "train_image_set",
        "eval_resolution",
        "threshold",
        "PSNR_budget",
        "SSIM_budget",
        "LPIPS_budget",
        "selected_budget",
        "selected_gaussian_count_mean",
    ]

    _write_csv(args.output / "observations.csv", observation_fields, observations)
    _write_csv(
        args.output / "scene_aggregates.csv", observation_fields, scene_aggregates
    )
    _write_csv(args.output / "aggregate.csv", aggregate_fields, aggregate)
    _write_csv(args.output / "marginal_gains.csv", marginal_fields, marginal)
    _write_csv(args.output / "requirements.csv", requirement_fields, requirements)
    _write_csv(
        args.output / "requirements_combined.csv", combined_fields, combined
    )
    plot_trends(aggregate, args.output / "gaussian_resolution_trends.png")
    report = build_report(observations, marginal, combined)
    (args.output / "report.md").write_text(report, encoding="utf-8")

    print(f"Wrote {len(observations)} observations to {args.output}")


if __name__ == "__main__":
    main()
