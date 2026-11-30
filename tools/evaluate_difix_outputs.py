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


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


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


def main():
    parser = argparse.ArgumentParser(description="Evaluate Difix3D post-processed outputs against 3DGS ground truth.")
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_paths = sorted((base_dir / "frames").glob("frame_*.png"))
    methods = {
        "difix3d_original": base_dir / "difix3d_original",
        "difix3d_rife": base_dir / "difix3d_rife",
        "difix3d_flow_rife": base_dir / "difix3d_flow_rife",
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device)

    rows = []
    for method, method_dir in methods.items():
        pred_paths = sorted(method_dir.glob("frame_*.png"))
        if len(pred_paths) != len(gt_paths):
            raise ValueError(f"{method}: frame count mismatch {len(pred_paths)} vs {len(gt_paths)}")
        for gt_path, pred_path in zip(gt_paths, pred_paths):
            gt = load_image(gt_path)
            pred = load_image(pred_path)
            rows.append({
                "method": method,
                "frame": int(gt_path.stem.split("_")[-1]),
                "psnr": psnr(pred, gt),
                "ssim": ssim(pred, gt),
                "lpips": lpips_value(lpips_model, pred, gt, device),
            })
            print(f"{method} {gt_path.stem}: PSNR={rows[-1]['psnr']:.3f}, SSIM={rows[-1]['ssim']:.4f}, LPIPS={rows[-1]['lpips']:.4f}")

    csv_path = output_dir / "difix_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        summary[method] = {
            "mean_psnr": float(np.mean([row["psnr"] for row in method_rows])),
            "mean_ssim": float(np.mean([row["ssim"] for row in method_rows])),
            "mean_lpips": float(np.mean([row["lpips"] for row in method_rows])),
            "frame_count": len(method_rows),
        }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
