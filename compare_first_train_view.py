"""Compare budgeted models on one original training view."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from PIL import ImageDraw, ImageFont

from lpipsPyTorch import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr


@dataclass(frozen=True)
class ModelRecord:
    name: str
    render_path: Path
    model_path: Path
    gaussian_budget: int
    gaussian_count: int
    gaussians_in_view: int
    render_width: int
    render_height: int


_HEAT_STOPS = torch.tensor(
    [
        [0.0, 0.0, 0.5],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ],
    dtype=torch.float32,
)


def _heatmap(normalized_error: torch.Tensor) -> torch.Tensor:
    values = normalized_error.flatten()
    buckets = torch.searchsorted(
        torch.linspace(0.2, 0.8, 4), values, right=False
    )
    starts = buckets.float() / 5.0
    fraction = (values - starts) / 0.2
    lower = _HEAT_STOPS[buckets]
    upper = _HEAT_STOPS[buckets + 1]
    rgb = torch.lerp(lower, upper, fraction[:, None])
    return rgb.T.reshape(3, *normalized_error.shape).clamp(0, 1)


def _load_tensor(path: Path, size: tuple[int, int]) -> torch.Tensor:
    with Image.open(path) as image:
        tensor = torchvision.transforms.functional.pil_to_tensor(
            image.convert("RGB")
        ).float()
        tensor /= 255.0
    tensor = F.interpolate(
        tensor.unsqueeze(0),
        size=size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    return tensor.clamp(0.0, 1.0)


def _save_metrics_plot(
    path: Path, gt: torch.Tensor, records: list[ModelRecord], metrics: list[dict]
) -> None:
    panels = [gt]
    for record, values in zip(records, metrics):
        render = _load_tensor(record.render_path, tuple(gt.shape[-2:]))
        error = (render - gt).abs().mean(dim=0, keepdim=True)
        normalized = (error / max(float(error.quantile(0.99)), 1e-6)).clamp(0, 1)
        panels.extend((render, _heatmap(normalized.squeeze(0))))

    grid = torchvision.utils.make_grid(
        torch.stack(panels), nrow=len(records) + 1, padding=8, pad_value=1.0
    )
    torchvision.utils.save_image(grid, path)
    with Image.open(path) as image:
        annotated = image.convert("RGB")
        draw = ImageDraw.Draw(annotated)
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)
        cell_width = gt.shape[-1] + 8
        row_height = gt.shape[-2] + 8
        labels = ["Original", *["Render | amplified error" for _ in records]]
        for index, label in enumerate(labels):
            x = 8 + index * cell_width
            y = 8
            box = (x, y, x + int(font.getlength(label)) + 24, y + 52)
            draw.rectangle(box, fill="black")
            draw.text((x + 12, y + 6), label, fill="white", font=font)
        for index, (record, values) in enumerate(zip(records, metrics)):
            x = 8 + (index + 1) * cell_width
            details = (
                f"{record.name} | {values['PSNR']:.3f} dB | "
                f"SSIM {values['SSIM']:.5f} | LPIPS {values['LPIPS']:.5f} | "
                f"in-view {record.gaussians_in_view:,}"
            )
            box = (x, row_height + 16, x + int(font.getlength(details)) + 24, row_height + 68)
            draw.rectangle(box, fill="black")
            draw.text((x + 12, row_height + 22), details, fill="white", font=font)
        annotated.save(path)


def _save_summary(path: Path, summary: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


def _save_csv(path: Path, records: list[ModelRecord], metrics: list[dict]) -> None:
    fieldnames = [
        "model",
        "render_resolution",
        "gaussian_budget",
        "gaussian_count_total",
        "gaussians_in_view",
        "PSNR",
        "SSIM",
        "LPIPS",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record, values in zip(records, metrics):
            writer.writerow(
                {
                    "model": record.name,
                    "render_resolution": f"{record.render_width}x{record.render_height}",
                    "gaussian_budget": record.gaussian_budget,
                    "gaussian_count_total": record.gaussian_count,
                    "gaussians_in_view": record.gaussians_in_view,
                    **{key: values[key] for key in ("PSNR", "SSIM", "LPIPS")},
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-manifest", type=Path, required=True)
    parser.add_argument("--image-set", default="images_2")
    parser.add_argument(
        "--source-image",
        type=Path,
        default=None,
        help="Source training image (default: derived from data/360_v2/bicycle).",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.render_manifest.open("r", encoding="utf-8") as file:
        render_manifest = json.load(file)
    records: list[ModelRecord] = []
    reference_width = 0
    reference_height = 0
    for item in render_manifest["records"]:
        if item["training_image_set"] != args.image_set:
            continue
        render_path = Path(item["output"])
        records.append(
            ModelRecord(
                name=f"g{item['gaussian_budget']}",
                render_path=render_path,
                model_path=Path(item["model_path"]),
                gaussian_budget=int(item["gaussian_budget"]),
                gaussian_count=int(item["gaussian_count"]),
                gaussians_in_view=int(item["visible_gaussian_count"]),
                render_width=int(item["width"]),
                render_height=int(item["height"]),
            )
        )
        reference_width = max(reference_width, int(item["width"]))
        reference_height = max(reference_height, int(item["height"]))

    records.sort(key=lambda record: record.gaussian_budget)

    if not records:
        raise RuntimeError(f"No renders found for image set {args.image_set}")

    camera_name = render_manifest["records"][0]["camera_image_name"]
    source_path = args.source_image
    if source_path is None:
        source_path = (
            Path(render_manifest["result_root"]).parents[2]
            / "data"
            / "360_v2"
            / "bicycle"
            / args.image_set
            / camera_name
        )
    gt = _load_tensor(source_path, (reference_height, reference_width))

    metrics: list[dict] = []
    for record in records:
        render = _load_tensor(
            record.render_path, (reference_height, reference_width)
        )
        pair_gt = gt.unsqueeze(0).cuda()
        pair_render = render.unsqueeze(0).cuda()
        metrics.append(
            {
                "PSNR": float(psnr(pair_render, pair_gt).item()),
                "SSIM": float(ssim(pair_render, pair_gt).item()),
                "LPIPS": float(
                    lpips(pair_render, pair_gt, net_type="vgg").squeeze().item()
                ),
            }
        )

    args.output.mkdir(parents=True, exist_ok=True)
    _save_csv(args.output / "metrics.csv", records, metrics)
    for record in records:
        render = _load_tensor(record.render_path, tuple(gt.shape[-2:]))
        error = (render - gt).abs().mean(dim=0, keepdim=True)
        amplified = (error / max(float(error.quantile(0.99)), 1e-6)).clamp(0, 1)
        torchvision.utils.save_image(
            _heatmap(amplified.squeeze(0)),
            args.output / f"{record.name}_absolute_error.png",
        )
        torchvision.utils.save_image(
            _heatmap(amplified.squeeze(0)),
            args.output / f"{record.name}_amplified_error.png",
        )
    _save_metrics_plot(args.output / "comparison.png", gt, records, metrics)
    _save_summary(
        args.output / "summary.json",
        {
            "camera_image_name": camera_name,
            "image_set": args.image_set,
            "evaluation_resolution": {
                "width": reference_width,
                "height": reference_height,
            },
            "resampling": "bicubic antialias only if needed",
            "lpips_network": "vgg",
            "gaussians_in_view_definition": "radii > 0 returned by the rasterizer",
            "models": [
                {
                    **vars(record),
                    **values,
                    "render_path": str(record.render_path),
                    "model_path": str(record.model_path),
                }
                for record, values in zip(records, metrics)
            ],
        },
    )
    print(f"Wrote comparison artifacts to {args.output}")


if __name__ == "__main__":
    main()
