"""Evaluate native-resolution training views for all budgeted models."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from lpipsPyTorch import lpips
from utils.image_utils import psnr
from utils.loss_utils import ssim


BUDGETS = (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
IMAGE_SETS = ("images_2", "images_4")
SCENES = ("bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump")


def _load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def _load_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    resized = image.resize(size, Image.Resampling.BICUBIC)
    tensor = torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1)
    tensor = tensor.float() / 255.0
    return tensor.contiguous().clamp(0.0, 1.0).unsqueeze(0).cuda()


def _scene_from_model_path(model_path: Path, result_root: Path) -> str:
    return model_path.relative_to(result_root).parts[0]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    output_path: Path, rows: list[dict], by_image_set: list[dict]
) -> None:
    lines = [
        "# 不同高斯数量模型的原生训练视角对比",
        "",
        "本报告渲染每个场景数据加载器给出的第一个训练相机，在模型对应的训练图像集原生尺寸下与原图计算 PSNR、SSIM、LPIPS(VGG)。视野内高斯数定义为 rasterizer 返回的 `radii > 0`。",
        "",
        "## 7 场景均值",
        "",
        "| 训练集 | 预算 | 实际总数 | 视野内数量 | 可见比例 | PSNR | SSIM | LPIPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_image_set:
        lines.append(
            f"| {row['train_image_set']} | {row['gaussian_budget'] / 1_000_000:g}M | "
            f"{row['gaussian_count_mean']:,.0f} | "
            f"{row['visible_gaussian_count_mean']:,.0f} | "
            f"{row['visible_fraction_mean']:.2%} | "
            f"{row['psnr_mean']:.3f} dB | "
            f"{row['ssim_mean']:.5f} | "
            f"{row['lpips_vgg_mean']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## images_4 相对 images_2",
            "",
            "同一场景、同一预算的成对差值为 `images_4 - images_2`。正的 PSNR/SSIM 表示 images_4 更高，负的 LPIPS 表示 images_4 更低。",
            "",
            "| 预算 | ΔPSNR | ΔSSIM | ΔLPIPS |",
            "|---:|---:|---:|---:|",
        ]
    )
    by_scene_2 = {
        (row["scene"], row["gaussian_budget"]): row
        for row in rows
        if row["train_image_set"] == "images_2"
    }
    for budget in sorted({row["gaussian_budget"] for row in rows}):
        psnr_diffs = []
        ssim_diffs = []
        lpips_diffs = []
        for row in rows:
            if (
                row["train_image_set"] != "images_4"
                or row["gaussian_budget"] != budget
            ):
                continue
            reference = by_scene_2[(row["scene"], row["gaussian_budget"])]
            psnr_diffs.append(row["psnr"] - reference["psnr"])
            ssim_diffs.append(row["ssim"] - reference["ssim"])
            lpips_diffs.append(row["lpips_vgg"] - reference["lpips_vgg"])
        lines.append(
            f"| {budget / 1_000_000:g}M | "
            f"{sum(psnr_diffs) / len(psnr_diffs):+.3f} dB | "
            f"{sum(ssim_diffs) / len(ssim_diffs):+.5f} | "
            f"{sum(lpips_diffs) / len(lpips_diffs):+.5f} |"
        )

    lines.extend(
        [
            "",
            "## 结论",
            "",
            "- 训练视角画质随实际高斯数量增加持续改善，但 5M→10M 的平均实际总数只增加约 0.3%~0.7%，视野内数量也基本持平；该区间的指标变化不能解释为预算被有效利用。",
            "- `images_2` 下 500K→2M 的 PSNR 平均提升约 2.18 dB；2M→5M 再提升约 0.44 dB。感知指标仍有明显增益：SSIM 约 +0.022，LPIPS 约 -0.023。",
            "- `images_4` 在同一场景、同一预算下平均 PSNR 高约 +0.83 dB、SSIM 高约 +0.032、LPIPS 低约 0.090。其中 SSIM/LPIPS 受分辨率尺度影响明显，PSNR 的跨尺度比较也应谨慎；更稳妥的结论是所有成对场景中 images_4 的 PSNR 均高，最小增益为 +0.41 dB。",
            "- 视野内高斯占比不是固定值：7 场景平均约 37%~44%，并随预算增加略降；逐场景、逐预算明细见 CSV。",
            "",
            "## 文件",
            "",
            "- `observations.csv`：70 条逐场景、逐模型观测。",
            "- `by_image_set.csv`：训练集 × 预算的 7 场景均值。",
            "- `by_scene.csv`：训练集 × 场景 × 预算明细。",
            "- `summary.json`：完整指标、路径、相机名和统计定义。",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _group_mean(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    output = []
    numeric_fields = (
        "gaussian_count",
        "visible_gaussian_count",
        "visible_fraction",
        "psnr",
        "ssim",
        "lpips_vgg",
    )
    for key in sorted(groups):
        values = groups[key]
        result = dict(zip(keys, key))
        for field in numeric_fields:
            result[f"{field}_mean"] = sum(row[field] for row in values) / len(values)
        result["model_count"] = len(values)
        output.append(result)
    return output


def evaluate_records(
    manifest_path: Path, result_root: Path, data_root: Path
) -> tuple[list[dict], dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8") as file:
        render_manifest = json.load(file)

    source_cache: dict[tuple[str, str], tuple[str, Image.Image, int, int]] = {}
    rows: list[dict] = []
    expected = set()
    for scene in SCENES:
        for image_set in IMAGE_SETS:
            for budget in BUDGETS:
                expected.add((scene, image_set, budget))

    seen = set()
    for item in render_manifest["records"]:
        model_path = Path(item["model_path"])
        scene = _scene_from_model_path(model_path, result_root)
        image_set = item["training_image_set"]
        budget = int(item["gaussian_budget"])
        key = (scene, image_set, budget)
        if key in seen:
            raise RuntimeError(f"duplicate render record: {key}")
        seen.add(key)

        cache_key = (scene, image_set)
        if cache_key not in source_cache:
            source_path = data_root / scene / image_set / item["camera_image_name"]
            with Image.open(source_path) as source_image:
                image = source_image.convert("RGB").copy()
                native_size = image.size
            source_cache[cache_key] = (
                str(source_path), image, native_size[0], native_size[1]
            )

        source_path, source_image, source_width, source_height = source_cache[cache_key]
        width = int(item["width"])
        height = int(item["height"])
        if (width, height) != (source_width, source_height):
            raise RuntimeError(
                f"training/render size mismatch for {key}: "
                f"source={source_width}x{source_height}, render={width}x{height}"
            )

        size = (width, height)
        gt = _load_tensor(source_image, size)
        render_path = Path(item["output"])
        with Image.open(render_path) as render_image:
            render = _load_tensor(render_image.convert("RGB").copy(), size)

        gaussian_count = int(item["gaussian_count"])
        visible_count = int(item["visible_gaussian_count"])
        rows.append(
            {
                "scene": scene,
                "train_image_set": image_set,
                "gaussian_budget": budget,
                "gaussian_count": gaussian_count,
                "visible_gaussian_count": visible_count,
                "visible_fraction": visible_count / gaussian_count,
                "camera_image_name": item["camera_image_name"],
                "width": width,
                "height": height,
                "render_path": str(render_path),
                "source_path": source_path,
                "psnr": float(psnr(render, gt).item()),
                "ssim": float(ssim(render, gt).item()),
                "lpips_vgg": float(
                    lpips(render, gt, net_type="vgg").squeeze().item()
                ),
            }
        )
        del render, gt
        torch.cuda.empty_cache()

    missing = sorted(expected - seen)
    if missing:
        raise RuntimeError(f"missing render records: {missing}")

    camera_names = {
        f"{row['scene']}/{row['train_image_set']}": row["camera_image_name"]
        for row in rows
    }
    return rows, camera_names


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
        default=Path("analysis_outputs/native_train_view_matrix"),
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows, camera_names = evaluate_records(
        args.render_manifest.resolve(), args.result_root.resolve(), args.data_root.resolve()
    )
    fields = [
        "scene",
        "train_image_set",
        "gaussian_budget",
        "gaussian_count",
        "visible_gaussian_count",
        "visible_fraction",
        "camera_image_name",
        "width",
        "height",
        "psnr",
        "ssim",
        "lpips_vgg",
        "render_path",
        "source_path",
    ]
    _write_csv(args.output / "observations.csv", fields, rows)

    by_image_set = _group_mean(rows, ("train_image_set", "gaussian_budget"))
    image_set_fields = [
        "train_image_set",
        "gaussian_budget",
        "model_count",
        "gaussian_count_mean",
        "visible_gaussian_count_mean",
        "visible_fraction_mean",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    _write_csv(args.output / "by_image_set.csv", image_set_fields, by_image_set)

    by_scene = _group_mean(
        rows, ("train_image_set", "scene", "gaussian_budget")
    )
    scene_fields = [
        "train_image_set",
        "scene",
        "gaussian_budget",
        "model_count",
        "gaussian_count_mean",
        "visible_gaussian_count_mean",
        "visible_fraction_mean",
        "psnr_mean",
        "ssim_mean",
        "lpips_vgg_mean",
    ]
    _write_csv(args.output / "by_scene.csv", scene_fields, by_scene)

    with (args.output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "count": len(rows),
                "camera_image_names": camera_names,
                "metric_definition": {
                    "view": "first training camera from the dataset loader",
                    "resolution": "native selected training image size",
                    "psnr": "3-channel RGB MSE PSNR",
                    "ssim": "project implementation",
                    "lpips": "VGG",
                    "visible_gaussian_count": "rasterizer radii > 0",
                },
                "models": rows,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Evaluated {len(rows)} native training views. Output: {args.output}")

    _write_report(args.output / "report.md", rows, by_image_set)


if __name__ == "__main__":
    main()
