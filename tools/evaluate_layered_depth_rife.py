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
from practical_rife_a6i.interpolation import _compute_padding, load_rife_model, make_inference
import torch.nn.functional as F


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


def soft_layer_mask(depth, split, softness):
    # Foreground: closer than split; background: farther than split.
    if softness <= 0:
        mask = (depth < split).astype(np.float32)
    else:
        mask = np.where(depth > 0, 1.0 / (1.0 + np.exp(-np.clip((split - depth) / max(softness, 1e-6), -30, 30))), 0.0)
    return mask[..., None].astype(np.float32)


def feather_mask(mask, size=31):
    if mask.ndim == 3:
        m = mask[..., 0]
    else:
        m = mask
    m = cv2.GaussianBlur(m, (size, size), 0)
    return m[..., None].astype(np.float32)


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
    parser = argparse.ArgumentParser(description="Evaluate foreground/background layered RIFE interpolation using threshold depth.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", type=float, default=7.0)
    parser.add_argument("--softness", type=float, default=0.2)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = output_dir / "layered_frames"
    compare_dir = output_dir / "comparison_frames"
    frame_dir.mkdir(exist_ok=True)
    compare_dir.mkdir(exist_ok=True)

    frames = [load_image(str(p)) for p in sorted((input_dir / "frames").glob("frame_*.png"))]
    height, width = frames[0].shape[:2]
    poses = {int(p["frame"]): p for p in json.loads((input_dir / "depth_maps/camera_poses.json").read_text(encoding="utf-8"))["poses"]}
    depth_dir = input_dir / "depth_maps" / f"depth_{str(args.threshold).replace('.', '_')}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device = load_rife_model(device=device)
    lpips_model = lpips.LPIPS(net="alex").to(device)
    padding = _compute_padding(height, width, args.scale)
    print(f"Frames: {len(frames)}, size: {width}x{height}, padding: {padding}, depth split: {args.split}")

    results = []
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(frames) - 1, args.stride):
            end = min(start + args.stride, len(frames) - 1)
            target_index = start + 1
            target = frames[target_index]
            a = frames[start]
            b = frames[end]

            depth_target = np.load(depth_dir / f"frame_{target_index:05d}.npy").astype(np.float32)
            target_mask = soft_layer_mask(depth_target, args.split, args.softness)

            # Generate masks at source frames. For this experiment use nearest available threshold depths.
            depth_a = np.load(depth_dir / f"frame_{start:05d}.npy").astype(np.float32)
            depth_b = np.load(depth_dir / f"frame_{end:05d}.npy").astype(np.float32)
            mask_a = soft_layer_mask(depth_a, args.split, args.softness)
            mask_b = soft_layer_mask(depth_b, args.split, args.softness)

            ta = F.pad(torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().to(device), padding)
            tb = F.pad(torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).float().to(device), padding)
            pred = make_inference(model, ta, tb, 1, args.scale)[0][0]
            pred = pred[:, :height, :width].detach().cpu().permute(1, 2, 0).numpy()

            # Separate source images into two layers using depth masks.
            fg_a = a * mask_a
            bg_a = a * (1.0 - mask_a)
            fg_b = b * mask_b
            bg_b = b * (1.0 - mask_b)

            fg_pred = make_inference(
                model,
                F.pad(torch.from_numpy(fg_a).permute(2, 0, 1).unsqueeze(0).float().to(device), padding),
                F.pad(torch.from_numpy(fg_b).permute(2, 0, 1).unsqueeze(0).float().to(device), padding),
                1,
                args.scale,
            )[0][0]
            fg_pred = fg_pred[:, :height, :width].detach().cpu().permute(1, 2, 0).numpy()

            bg_pred = make_inference(
                model,
                F.pad(torch.from_numpy(bg_a).permute(2, 0, 1).unsqueeze(0).float().to(device), padding),
                F.pad(torch.from_numpy(bg_b).permute(2, 0, 1).unsqueeze(0).float().to(device), padding),
                1,
                args.scale,
            )[0][0]
            bg_pred = bg_pred[:, :height, :width].detach().cpu().permute(1, 2, 0).numpy()

            # The foreground/background layer masks must sum to one.
            fg_mask_pred = feather_mask(soft_layer_mask(depth_target, args.split, 0.5), 21)
            layer_pred = fg_pred * fg_mask_pred + bg_pred * (1.0 - fg_mask_pred)

            p0 = psnr(pred, target)
            p1 = psnr(layer_pred, target)
            s1 = ssim(layer_pred, target)
            l1 = lpips_value(lpips_model, layer_pred, target, device)
            results.append({
                "frame": target_index,
                "source_left": start,
                "source_right": end,
                "rife_psnr": p0,
                "layered_psnr": p1,
                "layered_ssim": s1,
                "layered_lpips": l1,
                "depth_split": args.split,
            })
            outputs.append((target_index, layer_pred, pred))
            print(f"frame {target_index:05d}: RIFE PSNR={p0:.3f}, layered PSNR={p1:.3f}, SSIM={s1:.4f}, LPIPS={l1:.4f}")

            if end == len(frames) - 1:
                outputs.append((end, b, b))

    outputs.sort(key=lambda item: item[0])
    for index, layered, _ in outputs:
        save_image(layered, frame_dir / f"frame_{index:05d}.png")

    metrics_path = output_dir / "layered_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    video_path = output_dir / "ground_truth_vs_layered.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width * 2, height))
    for index, layered, base_rife in outputs:
        gt = frames[index]
        gt_bgr = cv2.cvtColor((gt * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        pred_bgr = cv2.cvtColor((np.clip(layered, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        left = add_label(gt_bgr, "3DGS Ground Truth")
        right = add_label(pred_bgr, f"Layered RIFE split={args.split}")
        combined = np.concatenate([left, right], axis=1)
        writer.write(combined)
        cv2.imwrite(str(compare_dir / f"frame_{index:05d}.png"), combined)
    writer.release()

    summary = {
        "threshold": args.threshold,
        "depth_split": args.split,
        "softness": args.softness,
        "mean_rife_psnr": float(np.mean([r["rife_psnr"] for r in results])),
        "mean_layered_psnr": float(np.mean([r["layered_psnr"] for r in results])),
        "mean_layered_ssim": float(np.mean([r["layered_ssim"] for r in results])),
        "mean_layered_lpips": float(np.mean([r["layered_lpips"] for r in results])),
        "frame_count": len(results),
        "comparison_video": str(video_path),
        "metrics_csv": str(metrics_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
