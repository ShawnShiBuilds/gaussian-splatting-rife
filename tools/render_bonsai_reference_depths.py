import argparse, json, math, os, sys
from pathlib import Path
import numpy as np
import torch
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GS_REPO = ROOT.parent / "gaussian-splatting"
sys.path.insert(0, str(GS_REPO))

from scene import Scene
from scene.gaussian_model import GaussianModel
from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

def make_camera(camera, width, height):
    from utils.graphics_utils import getProjectionMatrix
    fovx = camera.FoVx
    fovy = camera.FoVy
    world_view = camera.world_view_transform
    projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0,1).cuda()
    full_proj = world_view @ projection
    class C: pass
    c = C()
    c.image_width = width
    c.image_height = height
    c.FoVx = fovx
    c.FoVy = fovy
    c.world_view_transform = world_view
    c.full_proj_transform = full_proj
    c.camera_center = camera.camera_center
    return c

def render_depth(camera, gaussians, background):
    fields = set(GaussianRasterizationSettings._fields)
    kwargs = {
        "image_height": int(camera.image_height),
        "image_width": int(camera.image_width),
        "tanfovx": math.tan(camera.FoVx*0.5),
        "tanfovy": math.tan(camera.FoVy*0.5),
        "bg": background,
        "scale_modifier": 1.0,
        "viewmatrix": camera.world_view_transform,
        "projmatrix": camera.full_proj_transform,
        "sh_degree": gaussians.active_sh_degree,
        "campos": camera.camera_center,
        "prefiltered": False,
        "debug": False,
    }
    if "antialiasing" in fields: kwargs["antialiasing"] = False
    if "filter_variance" in fields: kwargs["filter_variance"] = 0.0
    if "alpha_threshold" in fields: kwargs["alpha_threshold"] = 0.0
    if "coverage_floor" in fields: kwargs["coverage_floor"] = False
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
    depth = depth.squeeze(0).detach().cpu().numpy()
    return depth

def main():
    ap = argparse.ArgumentParser()
    model = ModelParams(ap, sentinel=False)
    pipeline = PipelineParams(ap)
    ap.add_argument("--camera_indices", nargs="+", type=int, default=[0,30,60,90,120])
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--iteration", type=int, default=-1)
    args = ap.parse_args()
    model_args = model.extract(args)
    pipeline_args = pipeline.extract(args)
    model_args.pipeline = pipeline_args
    model_args.iteration = args.iteration
    with torch.no_grad():
        gaussians = GaussianModel(model_args.sh_degree)
        scene = Scene(model_args, gaussians, load_iteration=model_args.iteration, shuffle=False)
        train_cams = scene.getTrainCameras()
        background = torch.tensor([0.0,0.0,0.0], dtype=torch.float32, device="cuda")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        meta = {}
        for idx in args.camera_indices:
            cam = train_cams[idx]
            w = cam.image_width
            h = cam.image_height
            c = make_camera(cam, w, h)
            depth = render_depth(c, gaussians, background)
            # Resize to target resolution with nearest interpolation.
            depth_t = torch.from_numpy(depth).float().unsqueeze(0).unsqueeze(0)
            depth_resized = torch.nn.functional.interpolate(depth_t, size=(args.height,args.width), mode='nearest').squeeze().numpy()
            np.save(args.output_dir / f"depth_{idx:03d}.npy", depth_resized)
            # Save camera-to-world matrix by inverting world_view_transform.
            w2c = cam.world_view_transform.detach().cpu().numpy()
            c2w = np.linalg.inv(w2c)
            np.save(args.output_dir / f"pose_{idx:03d}.npy", c2w)
            # Save intrinsics for target resolution.
            fx = 0.5*args.width / math.tan(cam.FoVx*0.5)
            fy = 0.5*args.height / math.tan(cam.FoVy*0.5)
            K = np.array([[fx,0,args.width/2],[0,fy,args.height/2],[0,0,1]], dtype=np.float64)
            np.save(args.output_dir / f"K_{idx:03d}.npy", K)
            meta[idx] = {
                "image_name": cam.image_name,
                "original_width": w,
                "original_height": h,
                "target_width": args.width,
                "target_height": args.height,
            }
            print(f"Rendered depth for camera {idx} ({cam.image_name})")
        with open(args.output_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
