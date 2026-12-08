#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#

import json
from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render, render_super_resolved
from scene import Scene
from utils.general_utils import safe_state
from utils.loss_utils import ssim


def evenly_spaced_indices(total, count):
    if count <= 0 or count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def image_metrics(image, reference):
    image = image.clamp(0.0, 1.0)
    reference = reference.clamp(0.0, 1.0)
    mse = torch.mean((image - reference) ** 2)
    psnr = -10.0 * torch.log10(mse.clamp_min(1.0e-12))
    similarity = ssim(image.unsqueeze(0), reference.unsqueeze(0))
    return {"psnr": psnr.item(), "ssim": similarity.item()}


def bilinear_from_lowres(lowres, target_height, target_width, scale):
    virtual = F.interpolate(
        lowres.unsqueeze(0),
        scale_factor=scale,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    crop_top = (virtual.shape[-2] - target_height) // 2
    crop_left = (virtual.shape[-1] - target_width) // 2
    return virtual[
        :,
        crop_top:crop_top + target_height,
        crop_left:crop_left + target_width,
    ]


def timed_render(render_function):
    torch.cuda.synchronize()
    baseline_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = render_function()
    end.record()
    torch.cuda.synchronize()
    return (
        result,
        start.elapsed_time(end),
        max(0, torch.cuda.max_memory_allocated() - baseline_memory),
    )


def summarize(per_view, method, reference):
    values = [view["metrics"][reference][method] for view in per_view]
    return {
        "psnr": sum(value["psnr"] for value in values) / len(values),
        "ssim": sum(value["ssim"] for value in values) / len(values),
    }


def benchmark(dataset, iteration, pipeline, num_views, scales, output_path, save_views):
    dataset.data_device = "cpu"
    with torch.inference_mode():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        cameras = scene.getTrainCameras()
        indices = evenly_spaced_indices(len(cameras), num_views)
        background = torch.tensor(
            [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0],
            dtype=torch.float32,
            device="cuda",
        )

        output_path.mkdir(parents=True, exist_ok=True)
        preview_path = output_path / "previews"
        if save_views:
            preview_path.mkdir(exist_ok=True)

        first_camera = cameras[indices[0]]
        render(first_camera, gaussians, pipeline, background)
        for scale in scales:
            render_super_resolved(
                first_camera,
                gaussians,
                pipeline,
                background,
                scale=scale,
            )
        torch.cuda.synchronize()

        per_view = []
        for sample_number, camera_index in enumerate(
            tqdm(indices, desc="Benchmarking train views")
        ):
            camera = cameras[camera_index]
            gt = camera.original_image.cuda()
            native_result, native_ms, native_memory = timed_render(
                lambda: render(camera, gaussians, pipeline, background)
            )
            native = native_result["render"]
            view_result = {
                "camera_index": camera_index,
                "image_name": camera.image_name,
                "target_size": [camera.image_width, camera.image_height],
                "timing_ms": {"native": native_ms},
                "peak_memory_bytes": {"native": native_memory},
                "metrics": {
                    "ground_truth": {"native": image_metrics(native, gt)},
                    "native_render": {},
                },
            }
            preview_images = [gt, native]

            for scale in scales:
                sr_result, sr_ms, sr_memory = timed_render(
                    lambda scale=scale: render_super_resolved(
                        camera,
                        gaussians,
                        pipeline,
                        background,
                        scale=scale,
                        debug_aux=True,
                    )
                )
                hermite = sr_result["render"]
                bilinear = bilinear_from_lowres(
                    sr_result["render_lowres"],
                    camera.image_height,
                    camera.image_width,
                    scale,
                ).clamp(0.0, 1.0)
                method = f"sr{scale}"
                view_result["timing_ms"][method] = sr_ms
                view_result["peak_memory_bytes"][method] = sr_memory
                view_result["metrics"]["ground_truth"][f"bilinear{scale}"] = (
                    image_metrics(bilinear, gt)
                )
                view_result["metrics"]["ground_truth"][f"hermite{scale}"] = (
                    image_metrics(hermite, gt)
                )
                view_result["metrics"]["native_render"][f"bilinear{scale}"] = (
                    image_metrics(bilinear, native)
                )
                view_result["metrics"]["native_render"][f"hermite{scale}"] = (
                    image_metrics(hermite, native)
                )
                preview_images.extend((bilinear, hermite))

            if sample_number < save_views:
                torchvision.utils.save_image(
                    torch.stack(preview_images),
                    preview_path / f"{camera_index:05d}_{camera.image_name}.png",
                    nrow=2,
                    padding=2,
                )
            per_view.append(view_result)
            del gt, native, native_result, sr_result, hermite, bilinear

    methods = ["native"] + [
        method for scale in scales for method in (f"bilinear{scale}", f"hermite{scale}")
    ]
    summary = {
        "ground_truth": {
            method: summarize(per_view, method, "ground_truth") for method in methods
        },
        "native_render": {
            method: summarize(per_view, method, "native_render")
            for method in methods
            if method != "native"
        },
        "timing_ms": {
            method: sum(view["timing_ms"][method] for view in per_view) / len(per_view)
            for method in ["native"] + [f"sr{scale}" for scale in scales]
        },
        "peak_memory_bytes": {
            method: max(view["peak_memory_bytes"][method] for view in per_view)
            for method in ["native"] + [f"sr{scale}" for scale in scales]
        },
    }
    report = {
        "model_path": dataset.model_path,
        "source_path": dataset.source_path,
        "iteration": scene.loaded_iter,
        "split": "train",
        "note": "Training-view reconstruction metrics; cfg_args has eval=False.",
        "num_available_views": len(cameras),
        "sampled_indices": indices,
        "scales": scales,
        "device": torch.cuda.get_device_name(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "summary": summary,
        "per_view": per_view,
    }
    with open(output_path / "results.json", "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
    return report


def print_summary(report):
    print("\nGround-truth reconstruction metrics")
    for method, metrics in report["summary"]["ground_truth"].items():
        print(f"  {method:10s} PSNR {metrics['psnr']:8.3f}  SSIM {metrics['ssim']:.5f}")
    print("\nAgreement with native full-resolution rasterization")
    for method, metrics in report["summary"]["native_render"].items():
        print(f"  {method:10s} PSNR {metrics['psnr']:8.3f}  SSIM {metrics['ssim']:.5f}")
    print("\nGPU render timing and incremental peak memory")
    for method, timing in report["summary"]["timing_ms"].items():
        memory_mib = report["summary"]["peak_memory_bytes"][method] / (1024 ** 2)
        print(f"  {method:10s} {timing:8.3f} ms  {memory_mib:8.1f} MiB")


if __name__ == "__main__":
    parser = ArgumentParser(description="Benchmark render-only gradient super-resolution")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--num_views", default=10, type=int)
    parser.add_argument("--scales", nargs="+", choices=[2, 4], default=[2, 4], type=int)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save_views", default=3, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    output = args.output or Path(args.model_path) / "sr_benchmark"
    report = benchmark(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.num_views,
        args.scales,
        output,
        args.save_views,
    )
    print_summary(report)
    print(f"\nSaved report to {output / 'results.json'}")
