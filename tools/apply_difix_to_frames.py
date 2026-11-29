import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r"D:\AIProject\paper\Difix3D\src")

import cv2
import numpy as np
import torch
from PIL import Image
from pipeline_difix import DifixPipeline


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
    parser = argparse.ArgumentParser(description="Apply Difix3D post-processing to a directory of frames.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", default=r"D:\AIProject\paper\Difix3D\checkpoints\difix")
    parser.add_argument("--height", type=int, default=840)
    parser.add_argument("--width", type=int, default=1304)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--prompt", default="remove degradation")
    parser.add_argument("--timestep", type=int, default=199)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = sorted(input_dir.glob("frame_*.png"))
    if args.limit is not None:
        frame_paths = frame_paths[:args.limit]
    if not frame_paths:
        raise FileNotFoundError(f"No frame_*.png files in {input_dir}")

    dtype = torch.float16 if args.fp16 else torch.float32
    print(f"Loading Difix3D from {args.model_path} with dtype={dtype}")
    pipe = DifixPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    pipe.to("cuda")
    print(f"Processing {len(frame_paths)} frames")

    timings = []
    for i, frame_path in enumerate(frame_paths, start=1):
        image = Image.open(frame_path).convert("RGB")
        start_time = time.perf_counter()
        output = pipe(
            prompt=args.prompt,
            image=image,
            height=args.height,
            width=args.width,
            num_inference_steps=1,
            timesteps=[args.timestep],
            guidance_scale=0.0,
        ).images[0]
        elapsed = time.perf_counter() - start_time
        timings.append(elapsed)
        if output.size != image.size:
            output = output.crop((0, 0, image.width, image.height))
        output_path = output_dir / frame_path.name
        output.save(output_path)
        print(f"[{i}/{len(frame_paths)}] {frame_path.name}: {elapsed:.3f}s")

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "frame_count": len(frame_paths),
        "height": args.height,
        "width": args.width,
        "timestep": args.timestep,
        "fp16": args.fp16,
        "mean_seconds_per_frame": float(np.mean(timings)),
        "total_seconds": float(np.sum(timings)),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

