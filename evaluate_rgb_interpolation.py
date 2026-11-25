import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import lpips


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class InterpolationUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1), nn.SiLU(inplace=True))
        self.down1 = nn.Sequential(nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(64))
        self.down2 = nn.Sequential(nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(128))
        self.down3 = nn.Sequential(nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(256))
        self.bottleneck = ResidualBlock(256)
        self.up3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(128))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(64))
        self.up1 = nn.Sequential(nn.ConvTranspose2d(128, 32, 4, stride=2, padding=1), nn.SiLU(inplace=True), ResidualBlock(32))
        self.out = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, a, b):
        x = torch.cat([a, b], dim=1)
        s = self.stem(x)
        d1 = self.down1(s)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        z = self.bottleneck(d3)
        u3 = self.up3(z)
        u2 = self.up2(torch.cat([u3, d2], dim=1))
        u1 = self.up1(torch.cat([u2, d1], dim=1))
        residual = self.out(torch.cat([u1, s], dim=1))
        base = 0.5 * (a + b)
        return torch.sigmoid(torch.logit(base.clamp(1e-5, 1 - 1e-5)) + residual)


def load_image(path):
    image = Image.open(path).convert('RGB')
    return np.asarray(image).astype(np.float32) / 255.0


def to_tensor(image):
    return torch.from_numpy(image).permute(2, 0, 1).float()


def to_numpy(tensor):
    return tensor.detach().cpu().permute(1, 2, 0).numpy()


def save_image(image, path):
    array = (np.clip(image, 0, 1) * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def linear_interpolate(a, b):
    return 0.5 * a + 0.5 * b


def compute_flow(a, b):
    prev = cv2.cvtColor((a * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    next_ = cv2.cvtColor((b * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(prev, next_, None)
    return flow.astype(np.float32)


def flow_interpolate(a, b):
    forward = compute_flow(a, b)
    backward = compute_flow(b, a)
    h, w = a.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing='ij')
    half_forward = 0.5 * forward
    half_backward = 0.5 * backward
    map_a = np.stack([xx - half_backward[..., 0], yy - half_backward[..., 1]], axis=-1).astype(np.float32)
    map_b = np.stack([xx + half_forward[..., 0], yy + half_forward[..., 1]], axis=-1).astype(np.float32)
    warped_a = cv2.remap((a * 255.0).astype(np.uint8), map_a, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped_b = cv2.remap((b * 255.0).astype(np.uint8), map_b, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    result = 0.5 * warped_a.astype(np.float32) + 0.5 * warped_b.astype(np.float32)
    return result / 255.0


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _ssim_single(channel_a, channel_b):
    C1 = (0.01 ** 2)
    C2 = (0.03 ** 2)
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


def visualize_rows(images, labels, out_path):
    heights = [img.shape[0] for img in images]
    max_h = max(heights)
    widths = [img.shape[1] for img in images]
    canvas = Image.new('RGB', (sum(widths), max_h), 'black')
    x = 0
    for img in images:
        canvas.paste(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), (x, 0))
        x += img.shape[1]
    canvas.save(out_path)


class InterpolationDataset(Dataset):
    def __init__(self, frames, pairs, crop=256):
        self.frames = frames
        self.pairs = pairs
        self.crop = crop

    def __len__(self):
        return len(self.pairs) * 4

    def __getitem__(self, idx):
        pair_idx = idx // 4
        i, j, mid = self.pairs[pair_idx]
        a = self.frames[i]
        b = self.frames[j]
        target = self.frames[mid]
        h, w = a.shape[:2]
        top = random.randint(0, h - self.crop)
        left = random.randint(0, w - self.crop)
        a = a[top:top + self.crop, left:left + self.crop]
        b = b[top:top + self.crop, left:left + self.crop]
        target = target[top:top + self.crop, left:left + self.crop]
        return to_tensor(a), to_tensor(b), to_tensor(target)


def train_model(frames, pairs, output_dir, device, epochs=40):
    dataset = InterpolationDataset(frames, pairs)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    model = InterpolationUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        count = 0
        for a, b, target in loader:
            a = a.to(device)
            b = b.to(device)
            target = target.to(device)
            pred = model(a, b)
            loss = F.l1_loss(pred, target) + 0.1 * F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * a.shape[0]
            count += a.shape[0]
        scheduler.step()
        print(f'Epoch {epoch + 1}/{epochs}, loss={total / count:.6f}')
    model_path = os.path.join(output_dir, 'interpolation_unet.pth')
    torch.save(model.state_dict(), model_path)
    return model, model_path


def main():
    parser = argparse.ArgumentParser(description='Evaluate pure-RGB interpolation on 3DGS orbit frames.')
    parser.add_argument('--frames_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    frames_dir = Path(args.frames_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = sorted(frames_dir.glob('frame_*.png'))
    frames = [load_image(str(p)) for p in frame_paths]
    print(f'Loaded {len(frames)} frames from {frames_dir}')

    test_specs = [
        (2, [(0, 2, 1), (8, 10, 9), (16, 18, 17), (24, 26, 25)]),
        (4, [(0, 4, 2), (8, 12, 10), (16, 20, 18), (24, 28, 26)]),
        (8, [(0, 8, 4), (8, 16, 12), (16, 24, 20), (24, 32, 28)]),
    ]

    test_indices = set()
    for gap, pairs in test_specs:
        for i, j, mid in pairs:
            test_indices.update([i, j, mid])
    train_pairs = []
    for gap in [2, 4, 8]:
        for i in range(0, len(frames) - gap):
            mid = i + gap // 2
            if gap % 2 == 0 and not any(idx in test_indices for idx in [i, i + gap, mid]):
                train_pairs.append((i, i + gap, mid))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model_path:
        model = InterpolationUNet().to(device)
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.eval()
        model_path = args.model_path
    else:
        model, model_path = train_model(frames, train_pairs, str(output_dir), device, epochs=args.epochs)
        model.eval()

    lpips_model = lpips.LPIPS(net='alex').to(device)
    results = []
    for gap, pairs in test_specs:
        for i, j, mid in pairs:
            a = frames[i]
            b = frames[j]
            target = frames[mid]
            methods = {
                'linear': linear_interpolate(a, b),
                'flow': flow_interpolate(a, b),
            }
            with torch.no_grad():
                ta = to_tensor(a).unsqueeze(0).to(device)
                tb = to_tensor(b).unsqueeze(0).to(device)
                pred = model(ta, tb)[0]
            methods['learned_unet'] = to_numpy(pred)
            for method, result in methods.items():
                method_dir = output_dir / f'gap_{gap}' / method
                method_dir.mkdir(parents=True, exist_ok=True)
                out_path = method_dir / f'frame_{mid:03d}.png'
                save_image(result, out_path)
                p = psnr(result, target)
                s = ssim(result, target)
                l = lpips_value(lpips_model, result, target, device)
                results.append({
                    'gap': gap,
                    'pair': f'{i}-{j}',
                    'middle_frame': mid,
                    'method': method,
                    'psnr': p,
                    'ssim': s,
                    'lpips': l,
                    'image_path': str(out_path),
                })
                print(f'gap={gap}, pair={i}-{j}, method={method}, PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}')
            # Save a horizontal comparison sheet.
            compare_dir = output_dir / f'gap_{gap}' / 'comparisons'
            compare_dir.mkdir(parents=True, exist_ok=True)
            images = [target, methods['linear'], methods['flow'], methods['learned_unet']]
            labels = ['GT', 'linear', 'flow', 'learned_unet']
            sheet_path = compare_dir / f'frame_{mid:03d}.png'
            visualize_rows(images, labels, str(sheet_path))

    csv_path = output_dir / 'metrics.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['gap', 'pair', 'middle_frame', 'method', 'psnr', 'ssim', 'lpips', 'image_path'])
        writer.writeheader()
        writer.writerows(results)

    summary = {}
    for method in ['linear', 'flow', 'learned_unet']:
        method_results = [r for r in results if r['method'] == method]
        summary[method] = {
            'mean_psnr': float(np.mean([r['psnr'] for r in method_results])),
            'mean_ssim': float(np.mean([r['ssim'] for r in method_results])),
            'mean_lpips': float(np.mean([r['lpips'] for r in method_results])),
        }
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump({'model_path': str(model_path), 'summary': summary}, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

