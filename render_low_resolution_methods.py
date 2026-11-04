import os
from argparse import ArgumentParser
from copy import copy

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import safe_state


def render_view(view, gaussians, pipeline, background, train_test_exp):
    with torch.no_grad():
        package = render(
            view,
            gaussians,
            pipeline,
            background,
            use_trained_exp=train_test_exp,
        )
    return package


def make_camera_args(dataset, target_width, data_device="cpu"):
    args = copy(dataset)
    args.resolution = int(target_width)
    args.data_device = data_device
    return args


def to_pil(image):
    return torchvision.transforms.functional.to_pil_image(image.clamp(0, 1))


def build_sheet(images, labels, output_path):
    thumbnail_width, thumbnail_height = images[0].shape[2], images[0].shape[1]
    label_height = 34
    sheet = Image.new(
        "RGB",
        (thumbnail_width * 3, (thumbnail_height + label_height) * 2),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (image, label) in enumerate(zip(images, labels)):
        column = index % 3
        row = index // 3
        x = column * thumbnail_width
        y = row * (thumbnail_height + label_height)
        sheet.paste(to_pil(image), (x, y + label_height))
        draw.text((x + 12, y + 7), label, fill=(0, 0, 0))
    sheet.save(output_path)


def main():
    parser = ArgumentParser(description="Render low-resolution correction method comparisons")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--reference_width", default=1080, type=int)
    parser.add_argument("--low_width", default=540, type=int)
    parser.add_argument("--view_count", default=4, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    safe_state(args.quiet)
    dataset = model.extract(args)
    base_pipeline = pipeline.extract(args)
    downsample_factor = args.reference_width / args.low_width
    corrected_filter_variance = base_pipeline.raster_filter_variance / (
        downsample_factor * downsample_factor
    )

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False,
        resolution_scales=[],
    )
    camera_infos = list(scene.scene_info.train_cameras)
    if not camera_infos:
        camera_infos = list(scene.scene_info.test_cameras)
    camera_infos = camera_infos[: args.view_count]

    reference_args = make_camera_args(dataset, args.reference_width)
    low_args = make_camera_args(dataset, args.low_width)
    reference_views = cameraList_from_camInfos(
        camera_infos,
        1.0,
        reference_args,
        scene.scene_info.is_nerf_synthetic,
        False,
    )
    low_views = cameraList_from_camInfos(
        camera_infos,
        1.0,
        low_args,
        scene.scene_info.is_nerf_synthetic,
        False,
    )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    variants = {
        "reference_1080": None,
        "direct_h0.300_alpha1_255": None,
        "corrected_h0.075_alpha1_255": None,
        "corrected_h0.075_alpha1_1024": None,
        "coverage_floor_h0.075_alpha1_1024": None,
        "internal_2x2_h0.300": None,
    }
    output_root = os.path.abspath(args.output_path)
    for name in variants:
        os.makedirs(os.path.join(output_root, name), exist_ok=True)
    os.makedirs(os.path.join(output_root, "comparison_sheets"), exist_ok=True)

    for index, (reference_view, low_view) in enumerate(zip(reference_views, low_views)):
        reference_pipeline = copy(base_pipeline)
        reference_pipeline.raster_filter_variance = base_pipeline.raster_filter_variance
        reference_pipeline.raster_alpha_threshold = 1.0 / 255.0
        reference_pipeline.coverage_floor = False

        direct_pipeline = copy(base_pipeline)
        direct_pipeline.raster_filter_variance = base_pipeline.raster_filter_variance
        direct_pipeline.raster_alpha_threshold = 1.0 / 255.0
        direct_pipeline.coverage_floor = False

        corrected_pipeline = copy(base_pipeline)
        corrected_pipeline.raster_filter_variance = corrected_filter_variance
        corrected_pipeline.raster_alpha_threshold = 1.0 / 255.0
        corrected_pipeline.coverage_floor = False

        alpha_pipeline = copy(corrected_pipeline)
        alpha_pipeline.raster_alpha_threshold = 1.0 / 1024.0

        coverage_pipeline = copy(alpha_pipeline)
        coverage_pipeline.coverage_floor = True

        reference_package = render_view(
            reference_view,
            gaussians,
            reference_pipeline,
            background,
            dataset.train_test_exp,
        )
        reference_image = reference_package["render"].detach().cpu()

        direct_package = render_view(
            low_view,
            gaussians,
            direct_pipeline,
            background,
            dataset.train_test_exp,
        )
        direct_image = direct_package["render"].detach().cpu()

        corrected_package = render_view(
            low_view,
            gaussians,
            corrected_pipeline,
            background,
            dataset.train_test_exp,
        )
        corrected_image = corrected_package["render"].detach().cpu()

        alpha_package = render_view(
            low_view,
            gaussians,
            alpha_pipeline,
            background,
            dataset.train_test_exp,
        )
        alpha_image = alpha_package["render"].detach().cpu()

        coverage_package = render_view(
            low_view,
            gaussians,
            coverage_pipeline,
            background,
            dataset.train_test_exp,
        )
        coverage_image = coverage_package["render"].detach().cpu()

        internal_image = F.avg_pool2d(
            reference_image.unsqueeze(0),
            kernel_size=2,
            stride=2,
        ).squeeze(0)

        images = [
            reference_image,
            direct_image,
            corrected_image,
            alpha_image,
            coverage_image,
            internal_image,
        ]
        labels = list(variants.keys())
        filenames = {
            name: f"{index:05d}.png"
            for name in variants
        }

        torchvision.utils.save_image(
            reference_image,
            os.path.join(output_root, "reference_1080", filenames["reference_1080"]),
        )
        torchvision.utils.save_image(
            direct_image,
            os.path.join(output_root, "direct_h0.300_alpha1_255", filenames["direct_h0.300_alpha1_255"]),
        )
        torchvision.utils.save_image(
            corrected_image,
            os.path.join(output_root, "corrected_h0.075_alpha1_255", filenames["corrected_h0.075_alpha1_255"]),
        )
        torchvision.utils.save_image(
            alpha_image,
            os.path.join(output_root, "corrected_h0.075_alpha1_1024", filenames["corrected_h0.075_alpha1_1024"]),
        )
        torchvision.utils.save_image(
            coverage_image,
            os.path.join(output_root, "coverage_floor_h0.075_alpha1_1024", filenames["coverage_floor_h0.075_alpha1_1024"]),
        )
        torchvision.utils.save_image(
            internal_image,
            os.path.join(output_root, "internal_2x2_h0.300", filenames["internal_2x2_h0.300"]),
        )

        build_sheet(
            images,
            labels,
            os.path.join(output_root, "comparison_sheets", f"{index:05d}.png"),
        )
        print(f"Rendered {reference_view.image_name}")

    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()
