import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def add_label(image, label):
    out = image.copy()
    scale = max(0.6, out.shape[1] / 1600.0)
    thickness = max(1, int(round(2 * scale)))
    size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x, y = 24, 46
    cv2.rectangle(out, (x - 10, y - size[1] - 10), (x + size[0] + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def make_comparison_video(left_dir, right_dir, output_path, left_label, right_label, fps=30):
    left_paths = sorted(Path(left_dir).glob("frame_*.png"))
    right_paths = sorted(Path(right_dir).glob("frame_*.png"))
    if len(left_paths) != len(right_paths):
        raise ValueError(f"Frame count mismatch: {len(left_paths)} vs {len(right_paths)}")
    if not left_paths:
        raise FileNotFoundError(f"No frames in {left_dir}")

    first_left = cv2.imread(str(left_paths[0]))
    height, width = first_left.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * 2, height),
    )
    for left_path, right_path in zip(left_paths, right_paths):
        left = cv2.imread(str(left_path))
        right = cv2.imread(str(right_path))
        if left.shape != right.shape:
            right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
        left_labeled = add_label(left, left_label)
        right_labeled = add_label(right, right_label)
        combined = np.concatenate([left_labeled, right_labeled], axis=1)
        writer.write(combined)
    writer.release()
    return len(left_paths), str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Create Difix3D before/after comparison videos.")
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        {
            "left": base_dir / "frames",
            "right": base_dir / "difix3d_original",
            "output": output_dir / "original_3dgs_vs_difix3d.mp4",
            "left_label": "Original 3DGS",
            "right_label": "Difix3D 3DGS",
        },
        {
            "left": base_dir / "flow_assisted_rife" / "flow_rife_frames",
            "right": base_dir / "difix3d_flow_rife",
            "output": output_dir / "flow_rife_vs_difix3d.mp4",
            "left_label": "RAFT-flow RIFE",
            "right_label": "Difix3D RAFT-flow RIFE",
        },
        {
            "left": base_dir / "rife" / "rife_frames",
            "right": base_dir / "difix3d_rife",
            "output": output_dir / "rife_vs_difix3d.mp4",
            "left_label": "RIFE",
            "right_label": "Difix3D RIFE",
        },
    ]
    for job in jobs:
        count, path = make_comparison_video(
            job["left"],
            job["right"],
            job["output"],
            job["left_label"],
            job["right_label"],
            args.fps,
        )
        print(f"Created {path} with {count} frames")


if __name__ == "__main__":
    main()
