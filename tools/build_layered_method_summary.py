import json
from pathlib import Path

base = Path(r'analysis_outputs/garden_train_view_speed_rife/speed_2_5s')
rife = json.loads((base / 'rife/summary.json').read_text(encoding='utf-8'))
layered = {}
for name in ['layered_depth_split_7', 'layered_depth_split_5', 'layered_depth_split_9', 'layered_depth_median_6_8']:
    layered[name] = json.loads((base / name / 'summary.json').read_text(encoding='utf-8'))
out = {
    'rife': {
        'mean_psnr': rife['mean_psnr'],
        'mean_ssim': rife['mean_ssim'],
        'mean_lpips': rife['mean_lpips'],
    },
    'layered': layered,
}
path = base / 'layered_method_summary.json'
path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print(path)
