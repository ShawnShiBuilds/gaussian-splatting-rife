import argparse
import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torchvision
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix, getWorld2View2


@dataclass
class DummyPipe:
    convert_SHs_python: bool = False
    compute_cov3D_python: bool = False
    debug: bool = False
    antialiasing: bool = False


def matrix_to_list(matrix):
    return np.asarray(matrix).reshape(-1).tolist()


def rotation_to_quaternion(rotation):
    q = np.empty((4,), dtype=np.float64)
    q[0] = math.sqrt(max(0, 1 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2
    q[1] = (rotation[2, 1] - rotation[1, 2]) / (4 * q[0] + 1e-12)
    q[2] = (rotation[0, 2] - rotation[2, 0]) / (4 * q[0] + 1e-12)
    q[3] = (rotation[1, 0] - rotation[0, 1]) / (4 * q[0] + 1e-12)
    return q.tolist()


def look_at_camera(center, radius, height, yaw_deg, fovx, fovy, width, height_px, znear=0.01, zfar=100.0):
    center = np.asarray(center, dtype=np.float32)
    pos = np.array([
        center[0] + radius * math.cos(math.radians(yaw_deg)),
        height,
        center[2] + radius * math.sin(math.radians(yaw_deg)),
    ], dtype=np.float32)
    forward = center - pos
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = pos
    w2c = np.linalg.inv(c2w)
    R = np.ascontiguousarray(w2c[:3, :3].T)
    T = w2c[:3, 3].astype(np.float32)
    world_view = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full_proj = (world_view.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)

    fx = width / (2.0 * math.tan(fovx / 2.0))
    fy = height_px / (2.0 * math.tan(fovy / 2.0))
    pose = {
        'camera_to_world': matrix_to_list(c2w),
        'world_to_camera': matrix_to_list(w2c),
        'position': pos.astype(float).tolist(),
        'rotation_matrix': R.astype(float).tolist(),
        'quaternion_xyzw': rotation_to_quaternion(R.astype(np.float64)),
        'forward': forward.astype(float).tolist(),
        'right': right.astype(float).tolist(),
        'up': up.astype(float).tolist(),
        'fx': float(fx),
        'fy': float(fy),
        'cx': float(width / 2.0),
        'cy': float(height_px / 2.0),
        'fovx': float(fovx),
        'fovy': float(fovy),
        'znear': float(znear),
        'zfar': float(zfar),
    }
    return MiniCam(width, height_px, fovy, fovx, znear, zfar, world_view, full_proj), pose


def rasterization_settings(camera, gaussians, pipeline, background):
    fields = set(GaussianRasterizationSettings._fields)
    settings = {
        'image_height': int(camera.image_height),
        'image_width': int(camera.image_width),
        'tanfovx': math.tan(camera.FoVx * 0.5),
        'tanfovy': math.tan(camera.FoVy * 0.5),
        'bg': background,
        'scale_modifier': 1.0,
        'viewmatrix': camera.world_view_transform,
        'projmatrix': camera.full_proj_transform,
        'sh_degree': gaussians.active_sh_degree,
        'campos': camera.camera_center,
        'prefiltered': False,
        'debug': pipeline.debug,
    }
    if 'antialiasing' in fields:
        settings['antialiasing'] = pipeline.antialiasing
    if 'filter_variance' in fields:
        settings['filter_variance'] = 0.0
    if 'alpha_threshold' in fields:
        settings['alpha_threshold'] = 0.0
    if 'coverage_floor' in fields:
        settings['coverage_floor'] = False
    return GaussianRasterizationSettings(**settings)


def render_camera(camera, gaussians, pipeline, background):
    means2d = torch.zeros_like(gaussians.get_xyz, dtype=gaussians.get_xyz.dtype, device='cuda')
    rasterizer = GaussianRasterizer(raster_settings=rasterization_settings(camera, gaussians, pipeline, background))
    rendered_image, _, _ = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=means2d,
        shs=gaussians.get_features,
        colors_precomp=None,
        opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
        cov3D_precomp=None,
    )
    return rendered_image.clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description='Render a uniform circular-orbit 3DGS sequence.')
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--iteration', type=int, default=30000)
    parser.add_argument('--output', required=True)
    parser.add_argument('--frame_count', type=int, default=33)
    parser.add_argument('--start_yaw', type=float, default=0.0)
    parser.add_argument('--yaw_step', type=float, default=2.5)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=624)
    parser.add_argument('--radius', type=float, default=4.0)
    parser.add_argument('--camera_height', type=float, default=1.1)
    parser.add_argument('--center', type=float, nargs=3, default=[0.02, 0.4, 0.03])
    parser.add_argument('--fovy', type=float, default=1.40)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    ply_path = os.path.join(args.model_path, 'point_cloud', f'iteration_{args.iteration}', 'point_cloud.ply')
    if not os.path.isfile(ply_path):
        raise FileNotFoundError(ply_path)

    model = GaussianModel(sh_degree=3)
    model.load_ply(ply_path)
    background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device='cuda')
    pipeline = DummyPipe()
    manifest = {
        'model_path': os.path.abspath(args.model_path),
        'ply_path': os.path.abspath(ply_path),
        'frame_count': args.frame_count,
        'start_yaw_deg': args.start_yaw,
        'yaw_step_deg': args.yaw_step,
        'center': args.center,
        'radius': args.radius,
        'camera_height': args.camera_height,
        'width': args.width,
        'height': args.height,
        'fovy': args.fovy,
        'frames': []
    }
    camera_poses = []

    with torch.no_grad():
        for i in range(args.frame_count):
            yaw = args.start_yaw + i * args.yaw_step
            camera, pose = look_at_camera(args.center, args.radius, args.camera_height, yaw, args.fovy, args.fovy, args.width, args.height)
            image = render_camera(camera, model, pipeline, background)
            path = os.path.join(args.output, f'frame_{i:03d}.png')
            torchvision.utils.save_image(image, path)
            frame_pose = {
                'index': i,
                'image_path': os.path.basename(path),
                'yaw_deg': yaw,
                **pose,
            }
            manifest['frames'].append(frame_pose)
            camera_poses.append(frame_pose)

    with open(os.path.join(args.output, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output, 'camera_poses.json'), 'w', encoding='utf-8') as f:
        json.dump({'frame_count': args.frame_count, 'poses': camera_poses}, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(args.output, 'camera_poses.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(camera_poses[0].keys()))
        writer.writeheader()
        writer.writerows(camera_poses)

    print(f'Rendered {args.frame_count} frames to {args.output}')


if __name__ == '__main__':
    main()
