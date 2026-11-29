import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis_outputs" / "garden_train_view_speed_rife"
CASES = [
    ("slow", "speed_20s", 20.0),
    ("medium", "speed_10s", 10.0),
    ("fast", "speed_5s", 5.0),
    ("very_fast", "speed_2_5s", 2.5),
    ("extremely_fast", "speed_1_25s", 1.25),
    ("ultra_fast", "speed_0_5s", 0.5),
]


def main():
    rows = []
    for label, dirname, duration in CASES:
        case_dir = BASE / dirname
        meta = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
        rife = json.loads((case_dir / "rife" / "summary.json").read_text(encoding="utf-8"))
        metrics = list(csv.DictReader((case_dir / "rife" / "rife_metrics.csv").open(encoding="utf-8")))
        path_distance = sum(seg["distance_m"] for seg in meta["segments"])
        rotation = sum(seg["angle_deg"] for seg in meta["segments"])
        fps = float(meta["fps"])
        psnr_values = [float(row["psnr"]) for row in metrics]
        ssim_values = [float(row["ssim"]) for row in metrics]
        lpips_values = [float(row["lpips"]) for row in metrics]
        worst = min(metrics, key=lambda row: float(row["psnr"]))
        rows.append({
            "label": label,
            "duration_s": duration,
            "frame_count": meta["frame_count"],
            "fps": fps,
            "camera_path_m": path_distance,
            "camera_rotation_deg": rotation,
            "avg_translation_per_frame_m": path_distance / duration / fps,
            "avg_rotation_per_frame_deg": rotation / duration / fps,
            "mean_psnr": sum(psnr_values) / len(psnr_values),
            "mean_ssim": sum(ssim_values) / len(ssim_values),
            "mean_lpips": sum(lpips_values) / len(lpips_values),
            "min_psnr": min(psnr_values),
            "worst_frame": int(worst["frame"]),
            "comparison_video": str((case_dir / "rife" / "ground_truth_vs_rife.mp4").resolve()),
        })

    fields = list(rows[0].keys())
    csv_path = BASE / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path = BASE / "summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"cases": rows}, f, indent=2, ensure_ascii=False)
    for row in rows:
        print(
            f"{row['label']}: {row['duration_s']}s, {row['frame_count']} frames, "
            f"PSNR={row['mean_psnr']:.3f}, SSIM={row['mean_ssim']:.4f}, "
            f"LPIPS={row['mean_lpips']:.4f}, min PSNR={row['min_psnr']:.3f}"
        )


if __name__ == "__main__":
    main()
