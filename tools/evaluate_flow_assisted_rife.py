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
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

import lpips
from practical_rife_a6i.interpolation import _compute_padding, load_rife_model, make_inference


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(image, path):
    array = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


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


def to_tensor(image, device):
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)


def to_numpy(tensor):
    return tensor[0].detach().cpu().permute(1, 2, 0).numpy()


def pad_to_multiple(image, multiple=8):
    h, w = image.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, 0, 0
    return F.pad(image, (0, pad_w, 0, pad_h)), pad_w, pad_h


def warp_halfway(image, flow):
    b, c, h, w = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=image.device),
        torch.arange(w, device=image.device),
        indexing="ij",
    )
    identity = torch.stack((xx, yy), dim=0).unsqueeze(0).float()
    sample = identity + flow * 0.5
    sample[:, 0] = 2.0 * sample[:, 0] / (w - 1) - 1.0
    sample[:, 1] = 2.0 * sample[:, 1] / (h - 1) - 1.0
    return F.grid_sample(image, sample.permute(0, 2, 3, 1), align_corners=True)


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
    parser = argparse.ArgumentParser(description="Evaluate RAFT-flow-assisted RIFE interpolation.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--rife_scale", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted((input_dir / "frames").glob("frame_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {input_dir / 'frames'}")
    frames = [load_image(str(path)) for path in frame_paths]
    height, width = frames[0].shape[:2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RAFT-large and RIFE on {device}")
    raft_model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    rife_model, _ = load_rife_model(device=device)
    lpips_model = lpips.LPIPS(net="alex").to(device)

    rife_pad = _compute_padding(height, width, args.rife_scale)
    print(f"Frames: {len(frames)}, size: {width}x{height}, RIFE padding: {rife_pad}")

    method_dirs = {
        "rife": output_dir / "rife_frames",
        "flow_warp": output_dir / "flow_warp_frames",
        "flow_rife": output_dir / "flow_rife_frames",
    }
    for method_dir in method_dirs.values():
        method_dir.mkdir(parents=True, exist_ok=True)

    results = []
    outputs = {name: [] for name in method_dirs}
    with torch.no_grad():
        for start in range(0, len(frames) - 1, args.stride):
            end = min(start + args.stride, len(frames) - 1)
            target_index = start + 1
            target = frames[target_index]
            left = frames[start]
            right = frames[end]

            left_t = to_tensor(left, device)
            right_t = to_tensor(right, device)
            left_padded, pad_w, pad_h = pad_to_multiple(left_t)
            right_padded, _, _ = pad_to_multiple(right_t)

            flow_lr = raft_model(left_padded, right_padded)[-1]
            flow_rl = raft_model(right_padded, left_padded)[-1]
            left_mid = warp_halfway(left_padded, flow_lr)
            right_mid = warp_halfway(right_padded, flow_rl)
            left_mid = left_mid[:, :, :height, :width]
            right_mid = right_mid[:, :, :height, :width]
            flow_warp = 0.5 * left_mid + 0.5 * right_mid

            left_rife = F.pad(left_t, rife_pad)
            right_rife = F.pad(right_t, rife_pad)
            rife_pred = make_inference(rife_model, left_rife, right_rife, 1, args.rife_scale)[0]

            left_flow_rife = F.pad(left_mid, rife_pad)
            right_flow_rife = F.pad(right_mid, rife_pad)
            flow_rife_pred = make_inference(
                rife_model,
                left_flow_rife,
                right_flow_rife,
                1,
                args.rife_scale,
            )[0]

            for name, tensor in (
                ("rife", rife_pred),
                ("flow_warp", flow_warp),
                ("flow_rife", flow_rife_pred),
            ):
                pred = to_numpy(tensor[:, :, :height, :width])
                outputs[name].append((target_index, pred))
                p = psnr(pred, target)
                s = ssim(pred, target)
                l = lpips_value(lpips_model, pred, target, device)
                results.append({
                    "frame": target_index,
                    "source_left": start,
                    "source_right": end,
                    "method": name,
                    "psnr": p,
                    "ssim": s,
                    "lpips": l,
                })
                print(f"{name} frame {target_index:05d}: PSNR={p:.3f}, SSIM={s:.4f}, LPIPS={l:.4f}")

            if end == len(frames) - 1:
                for name in outputs:
                    outputs[name].append((end, frames[end]))

    # Build complete 75-frame sequences: source frames remain original, odd frames use interpolation.
    complete_sequences = {}
    for name, items in outputs.items():
        item_map = {index: image for index, image in items}
        complete = []
        for index in range(len(frames)):
            if index in item_map:
                complete.append((index, item_map[index]))
            else:
                complete.append((index, frames[index]))
        complete_sequences[name] = complete
        for index, image in complete:
            save_image(image, method_dirs[name] / f"frame_{index:05d}.png")

    metrics_path = output_dir / "flow_assisted_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = {}
    for name in method_dirs:
        rows = [row for row in results if row["method"] == name]
        summary[name] = {
            "mean_psnr": float(np.mean([row["psnr"] for row in rows])),
            "mean_ssim": float(np.mean([row["ssim"] for row in rows])),
            "mean_lpips": float(np.mean([row["lpips"] for row in rows])),
            "frame_count": len(rows),
        }

    video_path = output_dir / "ground_truth_vs_methods.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width * 3, height),
    )
    for index in range(len(frames)):
        gt = frames[index]
        tiles = []
        labels = ["3DGS Ground Truth", "RIFE", "RAFT-flow RIFE"]
        images = [
            gt,
            complete_sequences["rife"][index][1],
            complete_sequences["flow_rife"][index][1],
        ]
        for image, label in zip(images, labels):
            bgr = cv2.cvtColor((np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            tiles.append(add_label(bgr, label))
        combined = np.concatenate(tiles, axis=1)
        writer.write(combined)
    writer.release()

    summary_data = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "frame_count": len(frames),
        "interpolated_frame_count": len(results) // len(method_dirs),
        "rife_scale": args.rife_scale,
        "methods": summary,
        "comparison_video": str(video_path),
        "metrics_csv": str(metrics_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary_data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

