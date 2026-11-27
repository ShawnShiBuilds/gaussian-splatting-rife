import argparse, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GS_REPO = ROOT.parent / "gaussian-splatting"
sys.path.insert(0, str(GS_REPO))

from scene import Scene
from scene.gaussian_model import GaussianModel
from arguments import ModelParams, PipelineParams
from tools.render_bonsai_reference_depths import render_depth, make_camera

def main():
    ap = argparse.ArgumentParser()
    model = ModelParams(ap, sentinel=False)
    pipeline = PipelineParams(ap)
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
        test_cams = scene.getTestCameras()
        background = torch.tensor([0.0,0.0,0.0], dtype=torch.float32, device="cuda")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        test_meta = []
        unique_ref_indices = set()
        for test_idx, test_cam in enumerate(test_cams):
            test_center = test_cam.camera_center.detach().cpu().numpy()
            best_idx = None
            best_dist = float("inf")
            for train_idx, train_cam in enumerate(train_cams):
                train_center = train_cam.camera_center.detach().cpu().numpy()
                dist = float(np.linalg.norm(test_center-train_center))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = train_idx
            unique_ref_indices.add(best_idx)
            test_meta.append({
                "test_index": test_idx,
                "test_image_name": test_cam.image_name,
                "nearest_train_index": best_idx,
                "nearest_train_image_name": train_cams[best_idx].image_name,
                "distance": best_dist,
            })
        # Render depth for unique reference cameras.
        for idx in sorted(unique_ref_indices):
            cam = train_cams[idx]
            c = make_camera(cam, cam.image_width, cam.image_height)
            depth = render_depth(c, gaussians, background)
            depth_t = torch.from_numpy(depth).float().unsqueeze(0).unsqueeze(0)
            depth_resized = torch.nn.functional.interpolate(depth_t, size=(args.height,args.width), mode='nearest').squeeze().numpy()
            np.save(args.output_dir / f"depth_{idx:04d}.npy", depth_resized)
            w2c = cam.world_view_transform.detach().cpu().numpy()
            c2w = np.linalg.inv(w2c)
            np.save(args.output_dir / f"pose_{idx:04d}.npy", c2w)
            fx = 0.5*args.width / math.tan(cam.FoVx*0.5)
            fy = 0.5*args.height / math.tan(cam.FoVy*0.5)
            K = np.array([[fx,0,args.width/2],[0,fy,args.height/2],[0,0,1]], dtype=np.float64)
            np.save(args.output_dir / f"K_{idx:04d}.npy", K)
            print(f"Rendered ref depth {idx:04d} for test refs")
        with open(args.output_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(test_meta, f, indent=2)

if __name__ == "__main__":
    main()
