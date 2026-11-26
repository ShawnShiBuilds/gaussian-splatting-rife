import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torchvision
from scipy.spatial.transform import Rotation, Slerp

from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gaussian_renderer import GaussianModel
from scene import Scene
from utils.general_utils import safe_state
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def render_custom(cam, gaussians, background):
    import math
    fields = set(GaussianRasterizationSettings._fields)
    kwargs = {
        "image_height": int(cam.image_height),
        "image_width": int(cam.image_width),
        "tanfovx": math.tan(cam.FoVx * 0.5),
        "tanfovy": math.tan(cam.FoVy * 0.5),
        "bg": background,
        "scale_modifier": 1.0,
        "viewmatrix": cam.world_view_transform,
        "projmatrix": cam.full_proj_transform,
        "sh_degree": gaussians.active_sh_degree,
        "campos": cam.camera_center,
        "prefiltered": False,
        "debug": False,
    }
    if "antialiasing" in fields:
        kwargs["antialiasing"] = False
    if "filter_variance" in fields:
        kwargs["filter_variance"] = 0.0
    if "alpha_threshold" in fields:
        kwargs["alpha_threshold"] = 0.0
    if "coverage_floor" in fields:
        kwargs["coverage_floor"] = False
    settings = GaussianRasterizationSettings(**kwargs)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    means2d = torch.zeros_like(gaussians.get_xyz)
    rendering, radii, depth = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=means2d,
        shs=gaussians.get_features,
        opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
    )
    return rendering.clamp(0.0, 1.0)


def camera_center(R, T):
    return -R.T @ T


def rotation_angle_deg(Ra, Rb):
    relative = Ra.T @ Rb
    trace = np.clip(np.trace(relative), -1.0, 3.0)
    angle = math.acos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(angle)


def segment_metrics(cam_a, cam_b):
    pos_a = camera_center(cam_a.R, cam_a.T)
    pos_b = camera_center(cam_b.R, cam_b.T)
    dist = float(np.linalg.norm(pos_b - pos_a))
    angle = rotation_angle_deg(cam_a.R, cam_b.R)
    return dist, angle


def build_route(cameras, indices, loop):
    route = [cameras[i] for i in indices]
    if loop:
        route.append(cameras[indices[0]])
    return route


def compute_times(route, total_duration, linear_speed, angular_speed):
    metrics = []
    nominal_times = []
    for a, b in zip(route[:-1], route[1:]):
        dist, angle = segment_metrics(a, b)
        t_lin = dist / linear_speed
        t_rot = angle / angular_speed
        nominal = max(t_lin, t_rot)
        metrics.append({"distance_m": dist, "angle_deg": angle, "nominal_time_s": nominal})
        nominal_times.append(nominal)
    scale = total_duration / sum(nominal_times)
    times = [t * scale for t in nominal_times]
    for m, t in zip(metrics, times):
        m["scaled_time_s"] = t
    return metrics, times, scale


def interpolate_camera(cam_a, cam_b, alpha):
    pos_a = camera_center(cam_a.R, cam_a.T)
    pos_b = camera_center(cam_b.R, cam_b.T)
    pos = (1.0 - alpha) * pos_a + alpha * pos_b

    ra = Rotation.from_matrix(cam_a.R)
    rb = Rotation.from_matrix(cam_b.R)
    times = np.array([0.0, 1.0])
    slerp = Slerp(times, Rotation.concatenate([ra, rb]))
    rot = slerp(np.array([alpha]))[0].as_matrix()

    t = -rot @ pos
    return rot, t


def make_camera(cam, R, T, width, height, fovx, fovy):
    world_view = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0, 1).cuda()
    projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full_proj = (world_view.unsqueeze(0).bmm(projection.unsqueeze(0))).squeeze(0)
    from scene.cameras import MiniCam
    return MiniCam(width, height, fovy, fovx, 0.01, 100.0, world_view, full_proj)


def render_trajectory(args):
    with torch.no_grad():
        gaussians = GaussianModel(args.sh_degree)
        scene = Scene(args, gaussians, load_iteration=args.iteration, shuffle=False)
        train_cams = scene.getTrainCameras()
        route = build_route(train_cams, args.camera_indices, args.loop)

        metrics, seg_times, scale = compute_times(
            route,
            args.duration,
            args.linear_speed,
            args.angular_speed,
        )
        frame_count = int(round(args.duration * args.fps))
        times = np.arange(frame_count) / args.fps

        out_dir = Path(args.output_dir)
        frame_dir = out_dir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)

        bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        base_cam = route[0]
        width = base_cam.image_width
        height = base_cam.image_height
        fovx = base_cam.FoVx
        fovy = base_cam.FoVy

        segment_starts = np.cumsum([0.0] + seg_times[:-1]).tolist()
        segment_ends = np.cumsum(seg_times).tolist()

        frame_meta = []
        for idx, t in enumerate(times):
            seg_idx = 0
            for j, (s, e) in enumerate(zip(segment_starts, segment_ends)):
                if s <= t < e or (j == len(segment_starts) - 1 and t >= e):
                    seg_idx = j
                    break
            alpha = (t - segment_starts[seg_idx]) / seg_times[seg_idx]
            alpha = float(np.clip(alpha, 0.0, 1.0))
            cam_a = route[seg_idx]
            cam_b = route[seg_idx + 1]
            R, T = interpolate_camera(cam_a, cam_b, alpha)
            cam = make_camera(cam_a, R, T, width, height, fovx, fovy)
            rendering = render_custom(cam, gaussians, background)
            torchvision.utils.save_image(rendering, frame_dir / f"frame_{idx:05d}.png")
            frame_meta.append({
                "frame": idx,
                "time_s": float(t),
                "segment": seg_idx,
                "alpha": alpha,
                "from_camera": cam_a.image_name,
                "to_camera": cam_b.image_name,
            })

        video_path = out_dir / "trajectory.mp4"
        first = cv2.imread(str(frame_dir / "frame_00000.png"))
        height, width = first.shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
        for idx in range(frame_count):
            img = cv2.imread(str(frame_dir / f"frame_{idx:05d}.png"))
            writer.write(img)
        writer.release()

        meta = {
            "model_path": str(args.model_path),
            "output_dir": str(out_dir),
            "duration_s": args.duration,
            "fps": args.fps,
            "frame_count": frame_count,
            "camera_indices": args.camera_indices,
            "loop": args.loop,
            "linear_speed_m_per_s": args.linear_speed,
            "angular_speed_deg_per_s": args.angular_speed,
            "time_scale": scale,
            "segments": metrics,
            "segment_times_s": seg_times,
            "frames": frame_meta,
        }
        with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Render continuous trajectory between training views")
    model = ModelParams(parser, sentinel=False)
    pipeline = PipelineParams(parser)
    parser.add_argument("--camera_indices", nargs="+", type=int, required=True)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--linear_speed", type=float, default=1.0)
    parser.add_argument("--angular_speed", type=float, default=30.0)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    model_args = model.extract(args)
    pipeline_args = pipeline.extract(args)
    model_args.pipeline = pipeline_args
    model_args.iteration = args.iteration
    model_args.output_dir = args.output_dir
    model_args.duration = args.duration
    model_args.fps = args.fps
    model_args.camera_indices = args.camera_indices
    model_args.loop = args.loop
    model_args.linear_speed = args.linear_speed
    model_args.angular_speed = args.angular_speed
    safe_state(args.quiet)
    render_trajectory(model_args)


if __name__ == "__main__":
    main()
