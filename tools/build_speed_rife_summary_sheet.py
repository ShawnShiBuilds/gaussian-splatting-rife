from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

BASE = Path('analysis_outputs/garden_train_view_speed_rife')
CASES = [
    ('slow 20s', 'speed_20s'),
    ('medium 10s', 'speed_10s'),
    ('fast 5s', 'speed_5s'),
    ('very fast 2.5s', 'speed_2_5s'),
    ('extreme 1.25s', 'speed_1_25s'),
    ('ultra 0.5s', 'speed_0_5s'),
]

W, H = 480, 311
canvas = Image.new('RGB', (W * len(CASES), H * 2 + 30), 'white')
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default()
for col, (label, dirname) in enumerate(CASES):
    draw.text((col * W + 12, 7), label, fill='black', font=font)
    meta = json.loads((BASE / dirname / 'metadata.json').read_text(encoding='utf-8'))
    frame_count = meta['frame_count']
    frame_index = frame_count // 2
    gt_path = BASE / dirname / 'frames' / f'frame_{frame_index:05d}.png'
    rife_path = BASE / dirname / 'rife' / 'rife_frames' / f'frame_{frame_index:05d}.png'
    gt = Image.open(gt_path).resize((W, H))
    rife = Image.open(rife_path).resize((W, H))
    canvas.paste(gt, (col * W, 30))
    canvas.paste(rife, (col * W, 30 + H))
    draw.text((col * W + 12, 40), 'GT', fill='red', font=font)
    draw.text((col * W + 12, 35 + H), 'RIFE', fill='blue', font=font)
    draw.text((col * W + 12, 30 + H + H - 20), f'frame {frame_index}', fill='black', font=font)
out = BASE / 'summary_sheet.png'
canvas.save(out)
print(out)
