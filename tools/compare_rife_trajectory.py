import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import lpips
from practical_rife_a6i.interpolation import _compute_padding, load_rife_model, make_inference


def load_image(path):
    image = Image.open(path).convert("RGB")
    return np.asarray(image).astype(np.float32) / 255.0


def save_image(image, path):
    array = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def to_tensor(image, device):
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)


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


def add_label(image, label, color=(255, 255, 255)):
    out = image.copy()
    scale = max(0.6, out.shape[1] / 1600.0)
    thickness = max(1, int(round(2 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = cv2.getTextSize(label, font, scale, thickness)[0]
    x, y = 24, 46
    cv2.rectangle(out, (x - 10, y - size[1] - 10), (x + size[0] + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(out, label, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare a 3DGS trajectory video with RIFE interpolation.")
    parser.add_argument("--input_dir", required=True, help="Directory containing frames/ and metadata.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--save_comparison_frames", action="store_true", help="Also save each side-by-side frame as PNG")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    rife_dir = output_dir / "rife_frames"
    rife_dir.mkdir(parents=True, exist_ok=True)
    if args.save_comparison_frames:
        compare_dir = output_dir / "comparison_frames"
        compare_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted((input_dir / "frames").glob("frame_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {input_dir / 'frames'}")
    frames = [load_image(str(path)) for path in frame_paths]
    height, width = frames[0].shape[:2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Practical-RIFE A6I on {device}")
    model, device = load_rife_model(device=device)
    lpips_model = lpips.LPIPS(net="alex").to(device)

    padding = _compute_padding(height, width, args.scale)
    print(f"Frames: {len(frames)}, size: {width}x{height}, padding: {padding}, stride: {args.stride}")

    rife_frames = []
    inferred_rows = []
    with torch.inference_mode():
        for start in range(0, len(frames) - 1, args.stride):
            end = min(start + args.stride, len(frames) - 1)
            a = frames[start]
            b = frames[end]
            rife_frames.append((start, a, False))

            ta = F.pad(to_tensor(a, device), padding)
            tb = F.pad(to_tensor(b, device), padding)
            outputs = make_inference(model, ta, tb, end - start - 1, args.scale)
            for offset, output in enumerate(outputs, start=1):
                middle_index = start + offset
                pred = output[0, :, :height, :width].detach().cpu().permute(1, 2, 0).numpy()
                target = frames[middle_index]
                rife_frames.append((middle_index, pred, True))

                p = psnr(pred, target)
                s = ssim(pred, target)
                l = lpips_value(lpips_model, pred, target, device)
                inferred_rows.append({
                    "frame": middle_index,
                    "source_left": start,
                    "source_right": end,
                    "timestep": offset / (end - start),
                    "psnr": p,
                    "ssim": s,
                    "lpips": l,
                })
                print(f"RIFE frame {middle_index:05d}: PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}")

            if end == len(frames) - 1:
                rife_frames.append((end, b, False))

    if not inferred_rows:
        raise RuntimeError("No interpolated frames were generated")

    rife_frames.sort(key=lambda item: item[0])
    for index, image, is_interpolated in rife_frames:
        if is_interpolated:
            image = image.copy()
            marker_size = max(4, int(round(width * 0.006)))
            image[:marker_size, :marker_size, 0] = 1.0
            image[:marker_size, :marker_size, 1] = 0.0
            image[:marker_size, :marker_size, 2] = 0.0
        save_image(image, rife_dir / f"frame_{index:05d}.png")

    metrics_path = output_dir / "rife_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inferred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(inferred_rows)

    comparison_video = output_dir / "ground_truth_vs_rife.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(comparison_video), fourcc, args.fps, (width * 2, height))
    for index, (_, rife_image, is_interpolated) in enumerate(rife_frames):
        gt_image = frames[index]
        gt_bgr = cv2.cvtColor((gt_image * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        rife_bgr = cv2.cvtColor((np.clip(rife_image, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        left = add_label(gt_bgr, "3DGS Ground Truth")
        right = add_label(rife_bgr, "Practical-RIFE A6I")
        if is_interpolated:
            marker_size = max(4, int(round(width * 0.006)))
            right[:marker_size, :marker_size] = (0, 0, 255)
        combined = np.concatenate([left, right], axis=1)
        writer.write(combined)
        if args.save_comparison_frames:
            cv2.imwrite(str(compare_dir / f"frame_{index:05d}.png"), combined)
    writer.release()

    mean_psnr = float(np.mean([row["psnr"] for row in inferred_rows]))
    mean_ssim = float(np.mean([row["ssim"] for row in inferred_rows]))
    mean_lpips = float(np.mean([row["lpips"] for row in inferred_rows]))
    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "frame_count": len(rife_frames),
        "input_frame_count": len(frames),
        "stride": args.stride,
        "scale": args.scale,
        "fps": args.fps,
        "width": width,
        "height": height,
        "interpolated_frame_count": len(inferred_rows),
        "mean_psnr": mean_psnr,
        "mean_ssim": mean_ssim,
        "mean_lpips": mean_lpips,
        "comparison_video": str(comparison_video),
        "metrics_csv": str(metrics_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
