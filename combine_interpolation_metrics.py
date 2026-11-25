import csv
import json
from pathlib import Path

base = Path('analysis_outputs/garden_orbit_interpolation')
pure = base / 'pure_rgb' / 'metrics.csv'
rife = base / 'practical_rife_a6i_scale_2' / 'metrics.csv'
out = base / 'combined_metrics.csv'
rows = []
for path in [pure, rife]:
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
fields = ['gap', 'pair', 'middle_frame', 'method', 'psnr', 'ssim', 'lpips', 'image_path']
with open(out, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f'Wrote {len(rows)} rows to {out}')

summary = {}
for method in ['linear', 'flow', 'learned_unet', 'practical_rife_a6i']:
    vals = [r for r in rows if r['method'] == method]
    summary[method] = {
        'mean_psnr': sum(float(r['psnr']) for r in vals) / len(vals),
        'mean_ssim': sum(float(r['ssim']) for r in vals) / len(vals),
        'mean_lpips': sum(float(r['lpips']) for r in vals) / len(vals),
    }
print(json.dumps(summary, indent=2))
with open(base / 'combined_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
