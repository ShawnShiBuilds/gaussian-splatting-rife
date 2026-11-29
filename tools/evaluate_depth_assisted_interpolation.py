import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
import lpips
from kornia.geometry import warp_frame_depth


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(image, path):
    array = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _ssim_single(channel_a, channel_b):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    a = channel_a.astype(np.float64)
    b = channel_b.astype(np.float64)
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu_a_sq = mu_a ** 2
    mu_b_sq = mu_b ** 2
    mu_ab = mu_a * mu_b
    sigma_a_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu_ab
    num = (2 * mu_ab + C1) * (2 * sigma_ab + C2)
    den = (mu_a_sq + mu_b_sq + C1) * (sigma_a_sq + sigma_b_sq + C2)
    return float(np.mean(num / den))


def ssim(a, b):
    vals = [_ssim_single(a[..., c], b[..., c]) for c in range(a.shape[-1])]
    return float(np.mean(vals))


def lpips_value(model, a, b, device):
    ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2 - 1
    with torch.no_grad():
        return float(model(ta, tb).item())


def matrix_from_list(values):
    return np.asarray(values, dtype=np.float64).reshape(4, 4)


def intrinsics_from_pose(pose):
    width = int(pose["width"])
    height = int(pose["height"])
    fx = width / (2.0 * math.tan(float(pose["fovx"]) / 2.0))
    fy = height / (2.0 * math.tan(float(pose["fovy"]) / 2.0))
    K = np.eye(3)
    K[0, 0] = fx
    K[1, 1] = fy
    K[0, 2] = width / 2.0
    K[1, 2] = height / 2.0
    return K


def to_torch_image(image, device):
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)


def to_numpy_image(tensor):
    return tensor[0].detach().cpu().permute(1, 2, 0).numpy()


def add_label(image, label):
    out = image.copy()
    scale = max(0.6, out.shape[1] / 1600.0)
    thickness = max(1, int(round(2 * scale)))
    size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x, y = 24, 46
    cv2.rectangle(out, (x - 10, y - size[1] - 10), (x + size[0] + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="Depth-assisted interpolation using 3DGS depth and camera poses.")
    parser.add_argument("--input_dir", required=True, help="Directory containing frames/, depth_maps/, camera_poses.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    frame_paths = sorted((input_dir / "frames").glob("frame_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {input_dir / 'frames'}")
    frames = [load_image(str(path)) for path in frame_paths]
    height, width = frames[0].shape[:2]

    pose_data = json.loads((input_dir / "depth_maps" / "camera_poses.json").read_text(encoding="utf-8"))
    poses = {int(item["frame"]): item for item in pose_data["poses"]}
    thresholds = [0.2, 0.5, 0.8, 1.0]
    threshold_dirs = {
        threshold: input_dir / "depth_maps" / f"depth_{str(threshold).replace('.', '_')}"
        for threshold in thresholds
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device)

    results = []
    output_frames = {threshold: [] for threshold in thresholds}
    for start in range(0, len(frames) - 1, args.stride):
        end = min(start + args.stride, len(frames) - 1)
        target_index = start + 1
        target = frames[target_index]
        target_pose = poses[target_index]
        K = intrinsics_from_pose(target_pose)
        K_t = torch.from_numpy(K).unsqueeze(0).float().to(device)

        c2w_target = matrix_from_list(target_pose["camera_to_world"])

        left = frames[start]
        right = frames[end]
        left_pose = poses[start]
        right_pose = poses[end]
        w2c_left = matrix_from_list(left_pose["world_to_camera"])
        w2c_right = matrix_from_list(right_pose["world_to_camera"])

        left_trans = w2c_left @ c2w_target
        right_trans = w2c_right @ c2w_target
        left_trans_t = torch.from_numpy(left_trans).unsqueeze(0).float().to(device)
        right_trans_t = torch.from_numpy(right_trans).unsqueeze(0).float().to(device)

        left_image_t = to_torch_image(left, device)
        right_image_t = to_torch_image(right, device)

        for threshold, depth_dir in threshold_dirs.items():
            depth_path = depth_dir / f"frame_{target_index:05d}.npy"
            depth = np.load(depth_path).astype(np.float32)
            depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float().to(device)

            warped_left = warp_frame_depth(left_image_t, depth_t, left_trans_t, K_t)
            warped_right = warp_frame_depth(right_image_t, depth_t, right_trans_t, K_t)
            blended = 0.5 * warped_left + 0.5 * warped_right
            pred = to_numpy_image(blended)
            output_frames[threshold].append((target_index, pred))

            p = psnr(pred, target)
            s = ssim(pred, target)
            l = lpips_value(lpips_model, pred, target, device)
            results.append({
                "threshold": threshold,
                "frame": target_index,
                "source_left": start,
                "source_right": end,
                "psnr": p,
                "ssim": s,
                "lpips": l,
            })
            print(f"threshold={threshold}, frame={target_index:05d}: PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}")

    metrics_path = output_dir / "depth_assisted_metrics.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    for threshold in thresholds:
        threshold_dir = output_dir / f"threshold_{str(threshold).replace('.', '_')}"
        threshold_dir.mkdir(parents=True, exist_ok=True)
        for index, image in output_frames[threshold]:
            save_image(image, threshold_dir / f"frame_{index:05d}.png")

        video_path = output_dir / f"ground_truth_vs_depth_{str(threshold).replace('.', '_')}.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width * 2, height))
        for index, image in output_frames[threshold]:
            gt = frames[index]
            gt_bgr = cv2.cvtColor((gt * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            pred_bgr = cv2.cvtColor((np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            left = add_label(gt_bgr, "3DGS Ground Truth")
            right = add_label(pred_bgr, f"Depth-assisted {threshold}")
            combined = np.concatenate([left, right], axis=1)
            writer.write(combined)
        writer.release()

    summary = {}
    for threshold in thresholds:
        vals = [row for row in results if row["threshold"] == threshold]
        summary[str(threshold)] = {
            "mean_psnr": float(np.mean([row["psnr"] for row in vals])),
            "mean_ssim": float(np.mean([row["ssim"] for row in vals])),
            "mean_lpips": float(np.mean([row["lpips"] for row in vals])),
            "frame_count": len(vals),
        }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
