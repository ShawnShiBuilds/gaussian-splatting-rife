import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import lpips
from practical_rife_a6i.interpolation import _compute_padding, load_rife_model, make_inference


def load_image(path):
    image = Image.open(path).convert('RGB')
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


def compare_sheet(gt, pred, out_path):
    h, w = gt.shape[:2]
    heat = np.zeros((h, w, 3), dtype=np.uint8)
    diff = np.mean(np.abs(gt - pred), axis=2)
    norm = np.clip(diff / 0.15, 0.0, 1.0)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    sheet = np.concatenate([
        (gt * 255).astype(np.uint8),
        (pred * 255).astype(np.uint8),
        cv2.cvtColor(heat, cv2.COLOR_BGR2RGB),
    ], axis=1)
    Image.fromarray(sheet).save(out_path)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Practical-RIFE A6I on 3DGS orbit interpolation pairs.')
    parser.add_argument('--frames_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--scale', type=float, default=1.0)
    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = sorted(frames_dir.glob('frame_*.png'))
    frames = [load_image(str(path)) for path in frame_paths]
    print(f'Loaded {len(frames)} frames')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading Practical-RIFE A6I on {device}')
    model, device = load_rife_model(device=device)
    lpips_model = lpips.LPIPS(net='alex').to(device)

    height, width = frames[0].shape[:2]
    padding = _compute_padding(height, width, args.scale)
    print(f'Input size {width}x{height}, padding {padding}, scale {args.scale}')

    test_specs = [
        (2, [(0, 2, 1), (8, 10, 9), (16, 18, 17), (24, 26, 25)]),
        (4, [(0, 4, 2), (8, 12, 10), (16, 20, 18), (24, 28, 26)]),
        (8, [(0, 8, 4), (8, 16, 12), (16, 24, 20), (24, 32, 28)]),
    ]

    results = []
    with torch.inference_mode():
        for gap, pairs in test_specs:
            for i, j, mid in pairs:
                a = frames[i]
                b = frames[j]
                target = frames[mid]
                ta = to_tensor(a, device)
                tb = to_tensor(b, device)
                ta = F.pad(ta, padding)
                tb = F.pad(tb, padding)
                outputs = make_inference(model, ta, tb, gap - 1, args.scale)
                # For an even gap, the middle frame is the (gap//2)-th output.
                middle = outputs[gap // 2 - 1][0]
                pred = middle[:, :height, :width].detach().cpu().permute(1, 2, 0).numpy()

                method_dir = output_dir / f'gap_{gap}' / 'practical_rife_a6i'
                method_dir.mkdir(parents=True, exist_ok=True)
                out_path = method_dir / f'frame_{mid:03d}.png'
                save_image(pred, out_path)

                p = psnr(pred, target)
                s = ssim(pred, target)
                l = lpips_value(lpips_model, pred, target, device)
                row = {
                    'gap': gap,
                    'pair': f'{i}-{j}',
                    'middle_frame': mid,
                    'method': 'practical_rife_a6i',
                    'psnr': p,
                    'ssim': s,
                    'lpips': l,
                    'image_path': str(out_path),
                }
                results.append(row)
                print(f'gap={gap}, pair={i}-{j}, PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}')

                sheet_dir = output_dir / f'gap_{gap}' / 'comparisons'
                sheet_dir.mkdir(parents=True, exist_ok=True)
                sheet_path = sheet_dir / f'frame_{mid:03d}.png'
                compare_sheet(target, pred, sheet_path)

    csv_path = output_dir / 'metrics.csv'
    fields = ['gap', 'pair', 'middle_frame', 'method', 'psnr', 'ssim', 'lpips', 'image_path']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    by_gap = {}
    for gap in [2, 4, 8]:
        vals = [r for r in results if r['gap'] == gap]
        by_gap[gap] = {
            'mean_psnr': float(np.mean([r['psnr'] for r in vals])),
            'mean_ssim': float(np.mean([r['ssim'] for r in vals])),
            'mean_lpips': float(np.mean([r['lpips'] for r in vals])),
        }
    summary = {
        'model': 'Practical-RIFE A6I 0.1.7 / RIFE_HDv3 v4.25',
        'scale': args.scale,
        'overall': {
            'mean_psnr': float(np.mean([r['psnr'] for r in results])),
            'mean_ssim': float(np.mean([r['ssim'] for r in results])),
            'mean_lpips': float(np.mean([r['lpips'] for r in results])),
        },
        'by_gap': by_gap,
    }
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
