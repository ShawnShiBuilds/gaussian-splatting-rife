import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torchvision
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gaussian_renderer import GaussianModel
from scene import Scene
from utils.general_utils import safe_state
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def render_depth(cam, gaussians, background, threshold):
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
    result = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=means2d,
        shs=gaussians.get_features,
        colors_precomp=None,
        opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
        cov3D_precomp=None,
        opacity_threshold=threshold,
    )
    return result[2]


def interpolate_camera(cam_a, cam_b, alpha):
    pos_a = -cam_a.R.T @ cam_a.T
    pos_b = -cam_b.R.T @ cam_b.T
    pos = (1.0 - alpha) * pos_a + alpha * pos_b
    ra = Rotation.from_matrix(cam_a.R)
    rb = Rotation.from_matrix(cam_b.R)
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([ra, rb]))
    rot = slerp([alpha])[0].as_matrix()
    t = -rot @ pos
    return rot, t


def make_camera(base, R, T):
    world_view = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0, 1).cuda()
    projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=base.FoVx, fovY=base.FoVy).transpose(0, 1).cuda()
    full_proj = (world_view.unsqueeze(0).bmm(projection.unsqueeze(0))).squeeze(0)
    from scene.cameras import MiniCam
    return MiniCam(base.image_width, base.image_height, base.FoVy, base.FoVx, 0.01, 100.0, world_view, full_proj)


def matrix_to_list(m):
    return np.asarray(m).reshape(-1).tolist()


def main():
    parser = argparse.ArgumentParser(description="Render threshold depth maps and poses along training-view trajectory")
    model = ModelParams(parser, sentinel=False)
    pipeline = PipelineParams(parser)
    parser.add_argument("--camera_indices", nargs="+", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--linear_speed", type=float, default=1.0)
    parser.add_argument("--angular_speed", type=float, default=30.0)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.5, 0.8, 1.0])
    args = parser.parse_args()
    model_args = model.extract(args)
    pipeline_args = pipeline.extract(args)
    model_args.pipeline = pipeline_args
    model_args.iteration = args.iteration
    model_args.output_dir = args.output_dir
    model_args.duration = args.duration
    model_args.fps = args.fps
    model_args.camera_indices = args.camera_indices
    model_args.linear_speed = args.linear_speed
    model_args.angular_speed = args.angular_speed
    safe_state(args.quiet)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_dirs = {}
    for threshold in args.thresholds:
        d = out_dir / f"depth_{str(threshold).replace('.', '_')}"
        d.mkdir(exist_ok=True)
        depth_dirs[threshold] = d

    with torch.no_grad():
        gaussians = GaussianModel(model_args.sh_degree)
        scene = Scene(model_args, gaussians, load_iteration=args.iteration, shuffle=False)
        route = [scene.getTrainCameras()[i] for i in args.camera_indices]

        # Compute time allocation exactly like render_continuous_trajectory.py.
        def segment_metrics(a, b):
            pos_a = -a.R.T @ a.T
            pos_b = -b.R.T @ b.T
            dist = float(np.linalg.norm(pos_b - pos_a))
            relative = a.R.T @ b.R
            trace = np.clip(np.trace(relative), -1.0, 3.0)
            angle = math.degrees(math.acos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
            return dist, angle

        metrics = []
        nominal_times = []
        for a, b in zip(route[:-1], route[1:]):
            dist, angle = segment_metrics(a, b)
            nominal = max(dist / args.linear_speed, angle / args.angular_speed)
            metrics.append({"distance_m": dist, "angle_deg": angle, "nominal_time_s": nominal})
            nominal_times.append(nominal)
        scale = args.duration / sum(nominal_times)
        seg_times = [t * scale for t in nominal_times]
        for m, t in zip(metrics, seg_times):
            m["scaled_time_s"] = t

        frame_count = int(round(args.duration * args.fps))
        times = np.arange(frame_count) / args.fps
        segment_starts = np.cumsum([0.0] + seg_times[:-1]).tolist()
        segment_ends = np.cumsum(seg_times).tolist()

        background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        base = route[0]
        poses = []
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
            cam = make_camera(base, R, T)

            c2w = np.eye(4)
            c2w[:3, :3] = R.T
            c2w[:3, 3] = -R.T @ T
            w2c = np.linalg.inv(c2w)
            pose = {
                "frame": idx,
                "time_s": float(t),
                "segment": seg_idx,
                "alpha": alpha,
                "camera_to_world": matrix_to_list(c2w),
                "world_to_camera": matrix_to_list(w2c),
                "position": c2w[:3, 3].tolist(),
                "rotation_matrix": R.tolist(),
                "fovx": base.FoVx,
                "fovy": base.FoVy,
                "width": base.image_width,
                "height": base.image_height,
            }
            poses.append(pose)

            for threshold, depth_dir in depth_dirs.items():
                depth = render_depth(cam, gaussians, background, threshold)
                arr = depth[0].detach().cpu().numpy()
                valid = arr > 0
                if valid.any():
                    lo = float(arr[valid].min())
                    hi = float(arr[valid].max())
                    norm = np.zeros_like(arr, dtype=np.float32)
                    if hi > lo:
                        norm[valid] = (arr[valid] - lo) / (hi - lo)
                    norm_u8 = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
                else:
                    norm_u8 = np.zeros(arr.shape, dtype=np.uint8)
                Image.fromarray(norm_u8, mode="L").save(depth_dir / f"frame_{idx:05d}.png")
                np.save(depth_dir / f"frame_{idx:05d}.npy", arr.astype(np.float32))
            print(f"Rendered depth frame {idx + 1}/{frame_count}")

        with (out_dir / "camera_poses.json").open("w", encoding="utf-8") as f:
            json.dump({"frame_count": frame_count, "poses": poses}, f, indent=2)
        with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump({
                "model_path": str(args.model_path),
                "output_dir": str(out_dir),
                "duration_s": args.duration,
                "fps": args.fps,
                "frame_count": frame_count,
                "camera_indices": args.camera_indices,
                "thresholds": args.thresholds,
                "segments": metrics,
            }, f, indent=2)


if __name__ == "__main__":
    main()
