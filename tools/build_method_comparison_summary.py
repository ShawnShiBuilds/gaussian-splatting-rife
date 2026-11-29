import json
from pathlib import Path

base = Path('analysis_outputs/garden_train_view_speed_rife/speed_2_5s')
rife = json.loads((base / 'rife' / 'summary.json').read_text(encoding='utf-8'))
film = json.loads((base / 'film' / 'summary.json').read_text(encoding='utf-8'))
depth = json.loads((base / 'depth_assisted' / 'summary.json').read_text(encoding='utf-8'))
summary = {
    'trajectory': 'speed_2_5s',
    'duration_s': 2.5,
    'frame_count': 75,
    'interpolated_frame_count': 37,
    'rife': {
        'mean_psnr': rife['mean_psnr'],
        'mean_ssim': rife['mean_ssim'],
        'mean_lpips': rife['mean_lpips'],
    },
    'film': {
        'mean_psnr': film['mean_psnr'],
        'mean_ssim': film['mean_ssim'],
        'mean_lpips': film['mean_lpips'],
    },
    'depth_assisted': depth,
}
out = base / 'method_comparison_summary.json'
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(out)
