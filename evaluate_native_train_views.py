"""Evaluate budgeted models on one training view at all image resolutions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont

from lpipsPyTorch import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim


BUDGETS = (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
TRAINING_IMAGE_SETS = ("images_2", "images_4")
EVALUATION_IMAGE_SETS = ("images", "images_2", "images_4", "images_8", "images_16")
SCENES = ("bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump")
OBSERVATION_COUNT = 290
RESOLUTION_FACTORS = {
    "images": 1,
    "images_2": 2,
    "images_4": 4,
    "images_8": 8,
    "images_16": 16,
}


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def _load_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    resized = image.resize(size, Image.Resampling.BICUBIC)
    tensor = torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1)
    tensor = tensor.float().div_(255.0).clamp_(0.0, 1.0)
    return tensor.permute(0, 1, 2).unsqueeze(0).contiguous().cuda()


def _lpips_tiled(
    render: torch.Tensor, ground_truth: torch.Tensor, tile: int = 1024
) -> float:
    """Compute LPIPS as the mean of covering tiles to bound GPU activations."""
    _, _, height, width = render.shape
    if height <= tile and width <= tile:
        return float(_lpips_model(render, ground_truth).item())

    stride = tile
    tops = list(range(0, max(height - tile, 0), stride)) + [
        max(height - tile, 0)
    ]
    lefts = list(range(0, max(width - tile, 0), stride)) + [
        max(width - tile, 0)
    ]
    values = []
    for top in tops:
        for left in lefts:
            render_patch = render[
                :, :, top : top + tile, left : left + tile
            ].contiguous()
            gt_patch = ground_truth[
                :, :, top : top + tile, left : left + tile
            ].contiguous()
            distances = _lpips_model(render_patch, gt_patch)
            values.append(float(distances.item()))
            del render_patch, gt_patch, distances
    return sum(values) / len(values)


_VGG_LPIPS: LPIPS | None = None


def _lpips_model(render: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
    global _VGG_LPIPS
    if _VGG_LPIPS is None:
        _VGG_LPIPS = LPIPS(net_type="vgg").to(render.device).eval()
    return _VGG_LPIPS(render, ground_truth)


def _scene_from_model_path(model_path: Path, result_root: Path) -> str:
    return model_path.relative_to(result_root).parts[0]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _group_mean(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    numeric_fields = (
        "gaussian_count",
        "visible_gaussian_count",
        "visible_fraction",
        "psnr",
        "ssim",
        "lpips_vgg",
    )
    output = []
    for key in sorted(groups):
        values = groups[key]
        result = dict(zip(keys, key))
        for field in numeric_fields:
            result[f"{field}_mean"] = sum(row[field] for row in values) / len(values)
        result["model_count"] = len(values)
        output.append(result)
    return output


def _save_comparison(
    render: Image.Image,
    source: Image.Image,
    output_path: Path,
    metrics: dict,
) -> None:
    width, height = render.size
    scale = max(1, min(width, height) // 360)
    target_width = 360 * scale
    target_height = max(1, round(height * target_width / width))
    thumb_size = (target_width, target_height)
    render_thumb = render.resize(thumb_size, Image.Resampling.BICUBIC)
    source_thumb = source.resize(thumb_size, Image.Resampling.BICUBIC)
    absolute = ImageChops.difference(render_thumb, source_thumb).convert("L")
    absolute = absolute.point(lambda value: min(255, value * 5))

    label_height = 46
    canvas = Image.new(
        "RGB", (target_width * 3, target_height + label_height), "white"
    )
    canvas.paste(render_thumb, (0, label_height))
    canvas.paste(source_thumb, (target_width, label_height))
    canvas.paste(absolute, (target_width * 2, label_height))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", max(14, 8 * scale))
    except OSError:
        font = ImageFont.load_default()
    labels = (
        "Render",
        "GT",
        "Abs diff x5",
    )
    metric_text = (
        f"PSNR {metrics['psnr']:.3f} dB  "
        f"SSIM {metrics['ssim']:.5f}  LPIPS {metrics['lpips_vgg']:.5f}"
    )
    draw.text((8, 7), metric_text, fill=(0, 0, 0), font=font)
    for index, label in enumerate(labels):
        draw.text(
            (index * target_width + 8, 23),
            label,
            fill=(0, 0, 0),
            font=font,
        )
    canvas.save(output_path, quality=95)


def evaluate_records(
    manifest_path: Path,
    result_root: Path,
    data_root: Path,
    comparison_root: Path,
) -> tuple[list[dict], dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8") as file:
        render_manifest = json.load(file)

    source_cache: dict[tuple[str, str], tuple[str, Image.Image, int, int]] = {}
    rows: list[dict] = []
    available_sets = {
        scene: tuple(
            image_set
            for image_set in EVALUATION_IMAGE_SETS
            if (data_root / scene / image_set).is_dir()
        )
        for scene in SCENES
    }
    expected = {
        (scene, training_set, budget, evaluation_set)
        for scene, evaluation_sets in available_sets.items()
        for training_set in TRAINING_IMAGE_SETS
        for budget in BUDGETS
        for evaluation_set in evaluation_sets
    }
    seen = set()
    records = sorted(
        render_manifest["records"],
        key=lambda item: (
            item["training_image_set"],
            item["evaluation_image_set"],
            item["gaussian_budget"],
            Path(item["model_path"]).relative_to(result_root).parts[0],
        ),
    )

    for item in records:
        model_path = Path(item["model_path"])
        scene = _scene_from_model_path(model_path, result_root)
        training_set = item["training_image_set"]
        evaluation_set = item["evaluation_image_set"]
        budget = int(item["gaussian_budget"])
        key = (scene, training_set, budget, evaluation_set)
        if key in seen:
            raise RuntimeError(f"duplicate render record: {key}")
        seen.add(key)

        cache_key = (scene, evaluation_set)
        if cache_key not in source_cache:
            source_path = data_root / scene / evaluation_set / item["camera_image_name"]
            image = _load_rgb(source_path)
            source_cache[cache_key] = (
                str(source_path),
                image,
                image.size[0],
                image.size[1],
            )

        source_path, source_image, source_width, source_height = source_cache[cache_key]
        width = int(item["width"])
        height = int(item["height"])
        if (width, height) != (source_width, source_height):
            raise RuntimeError(
                f"evaluation/render size mismatch for {key}: "
                f"source={source_width}x{source_height}, render={width}x{height}"
            )

        render_path = Path(item["output"])
        render_image = _load_rgb(render_path)
        if render_image.size != (width, height):
            raise RuntimeError(
                f"render file size mismatch for {key}: {render_image.size}"
            )

        render_tensor = _load_tensor(render_image, (width, height))
        gt_tensor = _load_tensor(source_image, (width, height))
        metrics = {
            "psnr": float(psnr(render_tensor, gt_tensor).item()),
            "ssim": float(ssim(render_tensor, gt_tensor).item()),
            "lpips_vgg": _lpips_tiled(render_tensor, gt_tensor),
        }
        gaussian_count = int(item["gaussian_count"])
        visible_count = int(item["visible_gaussian_count"])

        comparison_path = (
            comparison_root
            / scene
            / training_set
            / f"g{budget}"
            / evaluation_set
            / f"{width}x{height}.jpg"
        )
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        _save_comparison(
            render_image, source_image, comparison_path, metrics
        )
        rows.append(
            {
                "scene": scene,
                "train_image_set": training_set,
                "evaluation_image_set": evaluation_set,
                "gaussian_budget": budget,
                "gaussian_count": gaussian_count,
                "visible_gaussian_count": visible_count,
                "visible_fraction": visible_count / gaussian_count,
                "camera_image_name": item["camera_image_name"],
                "width": width,
                "height": height,
                "resolution_factor": RESOLUTION_FACTORS[evaluation_set],
                **metrics,
                "render_path": str(render_path),
                "source_path": source_path,
                "comparison_path": str(comparison_path),
            }
        )
        del render_tensor, gt_tensor, render_image
        torch.cuda.empty_cache()
        print(
            f"[{len(rows)}/{len(records)}] {scene}/{training_set}/"
            f"{budget / 1_000_000:g}M/{evaluation_set}: "
            f"PSNR={metrics['psnr']:.3f} SSIM={metrics['ssim']:.5f} "
            f"LPIPS={metrics['lpips_vgg']:.5f}"
        )

    missing = sorted(expected - seen)
    if missing:
        raise RuntimeError(f"missing render records: {missing}")

    camera_names = {
        f"{row['scene']}": row["camera_image_name"] for row in rows
    }
    return rows, camera_names


def _format_budget(value: int) -> str:
    return f"{value / 1_000_000:g}M"


def _write_report(
    output_path: Path,
    rows: list[dict],
    by_matrix: list[dict],
    paired_differences: list[dict],
) -> None:
    lines = [
        "# 70 个模型的训练视角五档分辨率评测",
        "",
        f"本报告覆盖 7 个场景、`images_2/images_4` 两个训练集合、5 档高斯预算，共 70 个模型。每个模型都使用数据加载器给出的同一个第一位训练相机，在数据目录中实际存在的 `images`、`images_2`、`images_4`、`images_8`、`images_16` 原生尺寸下渲染，并与同目录原图计算 PSNR、SSIM 和 LPIPS(VGG)，共 {OBSERVATION_COUNT} 条观测。",
        "",
        "训练集合（`train_image_set`）表示模型训练时使用的目录；评测集合（`evaluation_image_set`）表示渲染与对比的目录。视野内高斯数定义为 rasterizer 返回的 `radii > 0`，因此同一模型在不同渲染分辨率下可以不同。",
        "",
        "数据检查结果：只有 `bicycle` 有 `images_16`；其余 6 个场景不存在该目录，因此未虚构生成 16 倍降采样图。实际观测数为 290 条：70 个模型中，10 个 bicycle 模型各有 5 个评测集合，60 个模型各有 4 个评测集合。",
        "",
        "## 总体矩阵",
        "",
        "| 评测集合 | 训练集合 | 预算 | 实际总数均值 | 视野内均值 | 可见率 | PSNR | SSIM | LPIPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_matrix:
        lines.append(
            f"| {row['evaluation_image_set']} | {row['train_image_set']} | "
            f"{_format_budget(row['gaussian_budget'])} | "
            f"{row['gaussian_count_mean']:,.0f} | "
            f"{row['visible_gaussian_count_mean']:,.0f} | "
            f"{row['visible_fraction_mean']:.2%} | "
            f"{row['psnr_mean']:.3f} | "
            f"{row['ssim_mean']:.5f} | "
            f"{row['lpips_vgg_mean']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 训练集合成对差异",
            "",
            "同一场景、同一评测集合、同一预算下，差值为 `images_4 - images_2`。正的 PSNR/SSIM 表示 images_4 训练模型更高；正的 LPIPS 表示 images_4 训练模型感知误差更大。",
            "",
            "| 评测集合 | 预算 | ΔPSNR | ΔSSIM | ΔLPIPS |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in paired_differences:
        lines.append(
            f"| {row['evaluation_image_set']} | "
            f"{_format_budget(row['gaussian_budget'])} | "
            f"{row['psnr_diff']:+.3f} dB | "
            f"{row['ssim_diff']:+.5f} | "
            f"{row['lpips_vgg_diff']:+.5f} |"
        )

    visible_by_eval = _group_mean(
        rows, ("evaluation_image_set", "gaussian_budget")
    )
    best_by_eval = {}
    for row in visible_by_eval:
        evaluation_set = row["evaluation_image_set"]
        if (
            evaluation_set not in best_by_eval
            or row["psnr_mean"] > best_by_eval[evaluation_set]["psnr_mean"]
        ):
            best_by_eval[evaluation_set] = row

    evaluation_order = {
        name: index for index, name in enumerate(EVALUATION_IMAGE_SETS)
    }
    lines.extend(
        [
            "",
            "## 视野内高斯数量",
            "",
            "| 评测集合 | 预算 | 实际总数均值 | 视野内均值 | 可见率 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in visible_by_eval:
        lines.append(
            f"| {row['evaluation_image_set']} | "
            f"{_format_budget(row['gaussian_budget'])} | "
            f"{row['gaussian_count_mean']:,.0f} | "
            f"{row['visible_gaussian_count_mean']:,.0f} | "
            f"{row['visible_fraction_mean']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 按评测分辨率的最佳预算",
            "",
            "下表按 7 场景平均 PSNR 选择最佳预算。`images_16` 只有 bicycle，不能外推到全数据集。",
            "",
            "| 评测集合 | 最佳预算 | PSNR | SSIM | LPIPS | 视野内均值 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for evaluation_set in sorted(
        best_by_eval, key=lambda name: evaluation_order[name]
    ):
        row = best_by_eval[evaluation_set]
        lines.append(
            f"| {row['evaluation_image_set']} | "
            f"{_format_budget(row['gaussian_budget'])} | "
            f"{row['psnr_mean']:.3f} | {row['ssim_mean']:.5f} | "
            f"{row['lpips_vgg_mean']:.5f} | "
            f"{row['visible_gaussian_count_mean']:,.0f} |"
        )

    native_rows = [
        row for row in rows if row["train_image_set"] == row["evaluation_image_set"]
    ]
    native_by_group = _group_mean(
        native_rows, ("train_image_set", "gaussian_budget")
    )
    lines.extend(
        [
            "",
            "## 训练分辨率原生结果",
            "",
            "| 训练集合 | 预算 | PSNR | SSIM | LPIPS |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in native_by_group:
        lines.append(
            f"| {row['train_image_set']} | {_format_budget(row['gaussian_budget'])} | "
            f"{row['psnr_mean']:.3f} | {row['ssim_mean']:.5f} | "
            f"{row['lpips_vgg_mean']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 解读注意",
            "",
            "- PSNR/SSIM/LPIPS 都在渲染和原图的原生像素尺寸上计算，没有先把不同评测集合重采样到同一尺寸。因此跨评测集合的绝对值包含分辨率尺度效应，不应把 5 个绝对指标直接当作同一质量标尺排序。",
            "- 大于 1024px 的图像使用覆盖式 1024px 瓦片计算 VGG-LPIPS，并对瓦片值取平均，以限制全分辨率 VGG 激活的显存占用；PSNR 和 SSIM 仍直接在整幅原生分辨率图像上计算。",
            "- 同一评测集合内比较不同预算、或比较 images_2/images_4 训练模型是成对可比的；跨评测集合时更稳妥的做法是看逐场景相对趋势和 CSV 明细。",
            "- 差异对照图为渲染图、原图和绝对差异图（差异乘 5 便于观察）三联布局，位于 `comparisons/`，逐条路径记录在 `observations.csv`。",
            "",
            "## 文件",
            "",
            f"- `observations.csv`：{OBSERVATION_COUNT} 条逐场景、逐模型、逐分辨率观测与对照图路径。",
            "- `by_evaluation_set.csv`：训练集合 × 评测集合 × 预算的 7 场景均值。",
            "- `by_scene.csv`：训练集合 × 场景 × 评测集合 × 预算明细。",
            "- `by_budget_evaluation_set.csv`：聚合全部 70 个模型的预算 × 评测集合结果。",
            "- `paired_training_set_differences.csv`：images_4 相对 images_2 的成对差异。",
            "- `summary.json`：完整指标、路径、相机名和统计定义。",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _paired_training_differences(rows: list[dict]) -> list[dict]:
    reference = {
        (row["scene"], row["evaluation_image_set"], row["gaussian_budget"]): row
        for row in rows
        if row["train_image_set"] == "images_2"
    }
    output = []
    for row in rows:
        if row["train_image_set"] != "images_4":
            continue
        base = reference[
            (row["scene"], row["evaluation_image_set"], row["gaussian_budget"])
        ]
        output.append(
            {
                "scene": row["scene"],
                "evaluation_image_set": row["evaluation_image_set"],
                "gaussian_budget": row["gaussian_budget"],
                "psnr_diff": row["psnr"] - base["psnr"],
                "ssim_diff": row["ssim"] - base["ssim"],
                "lpips_vgg_diff": row["lpips_vgg"] - base["lpips_vgg"],
            }
        )

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in output:
        groups[(row["evaluation_image_set"], row["gaussian_budget"])].append(row)
    means = []
    for key in sorted(groups):
        values = groups[key]
        means.append(
            {
                "evaluation_image_set": key[0],
                "gaussian_budget": key[1],
                "psnr_diff": sum(value["psnr_diff"] for value in values)
                / len(values),
                "ssim_diff": sum(value["ssim_diff"] for value in values)
                / len(values),
                "lpips_vgg_diff": sum(value["lpips_vgg_diff"] for value in values)
                / len(values),
            }
        )
    return means


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render-manifest",
        type=Path,
        default=Path(
            "results/360_v2_matrix_7scene_seed0_noaa/"
            "native_train_view_renders/manifest.json"
        ),
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results/360_v2_matrix_7scene_seed0_noaa"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/360_v2"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_outputs/train_view_resolution_matrix"),
    )
    args = parser.parse_args()

    output_root = args.output.resolve()
    comparison_root = output_root / "comparisons"
    output_root.mkdir(parents=True, exist_ok=True)
    rows, camera_names = evaluate_records(
        args.render_manifest.resolve(),
        args.result_root.resolve(),
        args.data_root.resolve(),
        comparison_root,
    )

    fields = [
        "scene",
        "train_image_set",
        "evaluation_image_set",
        "gaussian_budget",
        "gaussian_count",
        "visible_gaussian_count",
        "visible_fraction",
        "camera_image_name",
        "width",
        "height",
        "resolution_factor",
        "psnr",
        "ssim",
        "lpips_vgg",
        "render_path",
        "source_path",
        "comparison_path",
    ]
    _write_csv(output_root / "observations.csv", fields, rows)

    by_matrix = _group_mean(
        rows, ("train_image_set", "evaluation_image_set", "gaussian_budget")
    )
    matrix_fields = [
        "train_image_set",
        "evaluation_image_set",
        "gaussian_budget",
        "model_count",
        "gaussian_count_mean",
        "visible_gaussian_count_mean",
        "visible_fraction_mean",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    _write_csv(output_root / "by_evaluation_set.csv", matrix_fields, by_matrix)

    by_scene = _group_mean(
        rows,
        ("train_image_set", "scene", "evaluation_image_set", "gaussian_budget"),
    )
    scene_fields = [
        "train_image_set",
        "scene",
        "evaluation_image_set",
        "gaussian_budget",
        "model_count",
        "gaussian_count_mean",
        "visible_gaussian_count_mean",
        "visible_fraction_mean",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    _write_csv(output_root / "by_scene.csv", scene_fields, by_scene)

    by_budget_evaluation = _group_mean(
        rows, ("evaluation_image_set", "gaussian_budget")
    )
    budget_fields = [
        "evaluation_image_set",
        "gaussian_budget",
        "model_count",
        "gaussian_count_mean",
        "visible_gaussian_count_mean",
        "visible_fraction_mean",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    _write_csv(
        output_root / "by_budget_evaluation_set.csv",
        budget_fields,
        by_budget_evaluation,
    )

    paired = _paired_training_differences(rows)
    paired_fields = [
        "evaluation_image_set",
        "gaussian_budget",
        "psnr_diff",
        "ssim_diff",
        "lpips_vgg_diff",
    ]
    _write_csv(
        output_root / "paired_training_set_differences.csv", paired_fields, paired
    )

    with (output_root / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "count": len(rows),
                "camera_image_names": camera_names,
                "metric_definition": {
                    "view": "first training camera from the dataset loader",
                    "resolution": "native selected evaluation image size",
                    "psnr": "3-channel RGB MSE PSNR",
                    "ssim": "project implementation",
                    "lpips": "VGG",
                    "lpips_large_images": "mean of covering 1024px tiles",
                    "visible_gaussian_count": "rasterizer radii > 0",
                    "comparison_image": "render, GT, and absolute difference x5",
                },
                "models": rows,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    _write_report(
        output_root / "report.md", rows, by_matrix, paired
    )
    print(f"Evaluated {len(rows)} model-resolution combinations. Output: {output_root}")


if __name__ == "__main__":
    main()
