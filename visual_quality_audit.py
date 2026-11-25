import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255.0

def load_bgr(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255.0

def abs_error(a, b):
    return np.abs(a - b).mean(axis=2)

def dark_ratio(img, thresh=0.06):
    return float((img < thresh).mean())

def edge_density(diff, thresh=0.04):
    return float((diff > thresh).mean())

def crack_score(diff):
    # Long, thin, high-error structures are more crack-like than blobs.
    mask = (diff > 0.10).astype(np.uint8)
    if mask.sum() == 0:
        return 0.0
    skel = cv2.ximgproc.thinning(mask) if hasattr(cv2, 'ximgproc') else mask
    return float(skel.sum() / max(mask.sum(), 1))

def blur_score(img):
    lap = cv2.Laplacian((img * 255).astype(np.uint8), cv2.CV_64F)
    return float(lap.var())

def edge_iou(a, b):
    ea = cv2.Canny((a * 255).astype(np.uint8), 80, 200) > 0
    eb = cv2.Canny((b * 255).astype(np.uint8), 80, 200) > 0
    union = np.logical_or(ea, eb).sum()
    inter = np.logical_and(ea, eb).sum()
    return float(inter / union) if union else 1.0

def make_heatmap(diff):
    norm = np.clip(diff, 0, 0.15) / 0.15
    norm = (norm * 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)

def compose(gt, pred, heat, out_path):
    gt_rgb = cv2.cvtColor((gt * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    pred_rgb = cv2.cvtColor((pred * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    canvas = np.concatenate([gt_rgb, pred_rgb, heat_rgb], axis=1)
    Image.fromarray(canvas).save(out_path)

def main():
    metrics_path = Path('analysis_outputs/garden_orbit_interpolation/pure_rgb/metrics.csv')
    frames_dir = Path('analysis_outputs/garden_orbit_interpolation/frames')
    out_dir = Path('analysis_outputs/garden_orbit_interpolation/visual_audit')
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(metrics_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    audit_rows = []
    for r in rows:
        pred_path = Path(r['image_path'])
        gap = int(r['gap'])
        mid = int(r['middle_frame'])
        gt_path = frames_dir / f'frame_{mid:03d}.png'
        gt = load_bgr(gt_path)
        pred = load_bgr(pred_path)
        diff = abs_error(gt, pred)
        gt_gray = load_gray(gt_path)
        pred_gray = load_gray(pred_path)
        audit = {
            'gap': gap,
            'method': r['method'],
            'middle_frame': mid,
            'abs_error': float(diff.mean()),
            'dark_ratio': dark_ratio(pred_gray),
            'edge_density': edge_density(diff),
            'crack_score': crack_score(diff),
            'edge_iou': edge_iou(gt_gray, pred_gray),
            'blur_score': blur_score(pred_gray),
        }
        audit_rows.append(audit)
        method_dir = out_dir / f'gap_{gap}' / r['method']
        method_dir.mkdir(parents=True, exist_ok=True)
        heat = make_heatmap(diff)
        sheet_path = method_dir / f'frame_{mid:03d}_compare.png'
        compose(gt, pred, heat, sheet_path)
        audit['sheet_path'] = str(sheet_path)
    csv_out = out_dir / 'visual_audit.csv'
    fields = ['gap', 'method', 'middle_frame', 'abs_error', 'dark_ratio', 'edge_density', 'crack_score', 'edge_iou', 'blur_score', 'sheet_path']
    with open(csv_out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit_rows)
    # Summaries by method.
    summary = {}
    for method in ['linear', 'flow', 'learned_unet']:
        vals = [a for a in audit_rows if a['method'] == method]
        summary[method] = {
            'mean_abs_error': float(np.mean([a['abs_error'] for a in vals])),
            'mean_dark_ratio': float(np.mean([a['dark_ratio'] for a in vals])),
            'mean_edge_density': float(np.mean([a['edge_density'] for a in vals])),
            'mean_crack_score': float(np.mean([a['crack_score'] for a in vals])),
            'mean_edge_iou': float(np.mean([a['edge_iou'] for a in vals])),
            'mean_blur_score': float(np.mean([a['blur_score'] for a in vals])),
        }
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
