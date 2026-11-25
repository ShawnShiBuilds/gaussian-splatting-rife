from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

base = Path('analysis_outputs/garden_orbit_interpolation')
frames = base / 'frames'
gaps = [2, 4, 8]
mids = [1, 2, 4]
methods = [
    ('linear', base / 'pure_rgb'),
    ('flow', base / 'pure_rgb'),
    ('learned_unet', base / 'pure_rgb'),
    ('practical_rife_a6i', base / 'practical_rife_a6i_scale_2'),
]
W, H = 480, 312
canvas = Image.new('RGB', (W * (len(methods) + 1), H * len(gaps) + 30), 'white')
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default()
headers = ['GT'] + [name for name, _ in methods]
for j, name in enumerate(headers):
    draw.text((j * W + 10, 5), name, fill='black', font=font)
for i, (gap, mid) in enumerate(zip(gaps, mids)):
    gt = Image.open(frames / f'frame_{mid:03d}.png').resize((W, H))
    canvas.paste(gt, (0, 30 + i * H))
    for j, (name, root) in enumerate(methods):
        path = root / f'gap_{gap}' / name / f'frame_{mid:03d}.png'
        img = Image.open(path).resize((W, H))
        canvas.paste(img, ((j + 1) * W, 30 + i * H))
    draw.text((10, 30 + i * H + H - 22), f'gap={gap}', fill='red', font=font)
out = base / 'combined_summary_sheet.png'
canvas.save(out)
print(out)
