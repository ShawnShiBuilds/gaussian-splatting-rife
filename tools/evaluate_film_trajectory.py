import argparse
import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import lpips
import torch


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


def pad_to_multiple(image, multiple=64):
    h, w = image.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0, 0, 0)
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    return padded, (0, 0, pad_h, pad_w)


def crop(image, box, target_shape):
    top, left, pad_h, pad_w = box
    h, w = target_shape[:2]
    return image[top:top + h, left:left + w]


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
    parser = argparse.ArgumentParser(description="Evaluate FILM frame interpolation on a 3DGS trajectory.")
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    input_dir = Path(args.frames_dir)
    output_dir = Path(args.output_dir)
    frame_dir = output_dir / "film_frames"
    compare_dir = output_dir / "comparison_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    compare_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted((input_dir / "frames").glob("frame_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {input_dir / 'frames'}")
    frames = [load_image(str(path)) for path in frame_paths]
    height, width = frames[0].shape[:2]

    print(f"Loading FILM model: {args.model_path}")
    model = tf.saved_model.load(args.model_path)
    signature = model.signatures["serving_default"]
    output_key = "tf.__operators__.add_14"
    print(f"Model output key: {output_key}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device)

    film_frames = []
    rows = []
    for start in range(0, len(frames) - 1, args.stride):
        end = min(start + args.stride, len(frames) - 1)
        a = frames[start]
        b = frames[end]
        film_frames.append((start, a))

        a_padded, box_a = pad_to_multiple(a)
        b_padded, box_b = pad_to_multiple(b)
        result = signature(
            x0=tf.constant(a_padded[np.newaxis, ...], dtype=tf.float32),
            x1=tf.constant(b_padded[np.newaxis, ...], dtype=tf.float32),
            time=tf.constant([[0.5]], dtype=tf.float32),
        )
        pred_padded = result[output_key].numpy()[0]
        pred = crop(pred_padded, box_a, a.shape)

        target_index = start + 1
        target = frames[target_index]
        film_frames.append((target_index, pred))

        p = psnr(pred, target)
        s = ssim(pred, target)
        l = lpips_value(lpips_model, pred, target, device)
        rows.append({
            "frame": target_index,
            "source_left": start,
            "source_right": end,
            "psnr": p,
            "ssim": s,
            "lpips": l,
        })
        print(f"FILM frame {target_index:05d}: PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}")

        if end == len(frames) - 1:
            film_frames.append((end, b))

    film_frames.sort(key=lambda item: item[0])
    for index, image in film_frames:
        save_image(image, frame_dir / f"frame_{index:05d}.png")

    metrics_path = output_dir / "film_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    video_path = output_dir / "ground_truth_vs_film.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width * 2, height))
    for index, (_, image) in enumerate(film_frames):
        gt = frames[index]
        gt_bgr = cv2.cvtColor((gt * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        film_bgr = cv2.cvtColor((np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        left = add_label(gt_bgr, "3DGS Ground Truth")
        right = add_label(film_bgr, "FILM Style")
        combined = np.concatenate([left, right], axis=1)
        writer.write(combined)
        cv2.imwrite(str(compare_dir / f"frame_{index:05d}.png"), combined)
    writer.release()

    mean_psnr = float(np.mean([row["psnr"] for row in rows]))
    mean_ssim = float(np.mean([row["ssim"] for row in rows]))
    mean_lpips = float(np.mean([row["lpips"] for row in rows]))
    summary = {
        "model": "FILM Style",
        "frame_count": len(film_frames),
        "interpolated_frame_count": len(rows),
        "mean_psnr": mean_psnr,
        "mean_ssim": mean_ssim,
        "mean_lpips": mean_lpips,
        "comparison_video": str(video_path),
        "metrics_csv": str(metrics_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
