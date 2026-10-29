#!/usr/bin/env python3
"""Export a Spatial Vivid initial camera from the first 3DGS training view.

The output files match the formats accepted by spatial-vivid-toolkit:
- ``initial_camera_intrinsic.txt``: one COLMAP-style PINHOLE camera line.
- ``initial_camera_extrinsic.json``: one world-to-camera extrinsic in COLMAP
  convention expected by the Toolkit's glTF packer.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_cfg_args(path: Path) -> Dict[str, Any]:
    """Parse the ``Namespace(...)`` string written by 3DGS training."""
    text = path.read_text(encoding="utf-8").strip()
    tree = ast.parse(text, mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0].value, ast.Call):
        raise ValueError(f"Unsupported cfg_args format in {path}")
    call = tree.body[0].value
    if not isinstance(call.func, ast.Name) or call.func.id != "Namespace":
        raise ValueError(f"Unsupported cfg_args format in {path}")
    return {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in call.keywords
        if keyword.arg is not None
    }


def _training_image_names(cfg: Dict[str, Any]) -> list[str] | None:
    source = Path(cfg["source_path"])
    transforms = source / "transforms_train.json"
    if transforms.is_file():
        frames = json.loads(transforms.read_text(encoding="utf-8")).get("frames", [])
        return [Path(str(frame.get("file_path", ""))).name for frame in frames]

    # COLMAP datasets may place test cameras before training cameras in
    # cameras.json. Recover the training order from the original scene info.
    sparse = source / "sparse" / "0"
    if (sparse / "images.bin").is_file() and (sparse / "cameras.bin").is_file():
        from scene.dataset_readers import readColmapSceneInfo

        scene_info = readColmapSceneInfo(
            str(source),
            str(cfg.get("images", "images")),
            str(cfg.get("depths", "")),
            bool(cfg.get("eval", False)),
            bool(cfg.get("train_test_exp", False)),
        )
        return [camera.image_name for camera in scene_info.train_cameras]
    return None


def _effective_resolution(
    image_path: Path, resolution: Any
) -> Tuple[int, int] | None:
    """Apply 3DGS loadCam resolution logic to the source image size."""
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
    except (FileNotFoundError, OSError):
        return None

    if resolution in (1, 2, 4, 8):
        scale = float(resolution)
    elif resolution == -1:
        scale = width / 1600.0 if width > 1600 else 1.0
    else:
        scale = float(width) / float(resolution)

    return round(width / scale), round(height / scale)


def _colmap_intrinsics(source: Path, image_name: str) -> Tuple[int, str, int, int, list[float]] | None:
    """Read exact intrinsics for a named COLMAP image when available."""
    sparse = source / "sparse" / "0"
    try:
        if (sparse / "images.bin").is_file() and (sparse / "cameras.bin").is_file():
            from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

            extrinsics = read_extrinsics_binary(str(sparse / "images.bin"))
            intrinsics = read_intrinsics_binary(str(sparse / "cameras.bin"))
        elif (sparse / "images.txt").is_file() and (sparse / "cameras.txt").is_file():
            from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

            extrinsics = read_extrinsics_text(str(sparse / "images.txt"))
            intrinsics = read_intrinsics_text(str(sparse / "cameras.txt"))
        else:
            return None

        image = next((item for item in extrinsics.values() if item.name == image_name), None)
        if image is None:
            return None
        camera = intrinsics[image.camera_id]
        return camera.id, camera.model, camera.width, camera.height, list(camera.params)
    except Exception:
        return None


def export_initial_camera(model_dir: Path | str, output_dir: Path | str | None = None) -> Dict[str, Any]:
    """Write initial-camera files for the first training view of a 3DGS model."""
    model_dir = Path(model_dir)
    cameras_path = model_dir / "cameras.json"
    cfg_path = model_dir / "cfg_args"
    if not cameras_path.is_file():
        raise FileNotFoundError(f"cameras.json not found: {cameras_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"cfg_args not found: {cfg_path}")

    cfg = parse_cfg_args(cfg_path)
    cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
    if not cameras:
        raise ValueError("cameras.json contains no cameras")

    training_names = _training_image_names(cfg)
    camera = cameras[0]
    if training_names:
        wanted = training_names[0]
        matches = [item for item in cameras if item.get("img_name") == wanted]
        if not matches:
            raise ValueError(f"first training camera {wanted!r} is missing from cameras.json")
        camera = matches[0]
    elif cfg.get("eval", False):
        raise ValueError(
            "Cannot identify the first training camera for eval datasets without source metadata"
        )

    source = Path(cfg["source_path"])
    image_path = source / str(cfg.get("images", "images")) / str(camera["img_name"])
    effective_size = _effective_resolution(image_path, cfg.get("resolution", 1))
    if effective_size is None:
        # Fallback when the source image has been moved. cameras.json stores
        # the original COLMAP image dimensions.
        original_width, original_height = int(camera["width"]), int(camera["height"])
        resolution = cfg.get("resolution", 1)
        scale = float(resolution) if resolution in (1, 2, 4, 8) else 1.0
        effective_size = round(original_width / scale), round(original_height / scale)

    effective_width, effective_height = effective_size
    colmap_intr = _colmap_intrinsics(source, str(camera["img_name"]))
    if colmap_intr is not None:
        camera_id, _, original_width, original_height, params = colmap_intr
        if len(params) >= 4:
            fx, fy, cx, cy = (float(value) for value in params[:4])
        elif len(params) == 3:
            fx = fy = float(params[0])
            cx, cy = float(params[1]), float(params[2])
        else:
            raise ValueError(f"Unsupported COLMAP intrinsics: {params}")
    else:
        camera_id = int(camera.get("id", 1)) or 1
        original_width, original_height = int(camera["width"]), int(camera["height"])
        fx, fy = float(camera["fx"]), float(camera["fy"])
        cx, cy = original_width / 2.0, original_height / 2.0

    scale_x = effective_width / float(original_width)
    scale_y = effective_height / float(original_height)
    effective_fx = fx * scale_x
    effective_fy = fy * scale_y
    effective_cx = cx * scale_x
    effective_cy = cy * scale_y

    # cameras.json stores the camera-to-world rotation and camera center.
    # spatial-vivid-toolkit expects world-to-camera COLMAP R and t.
    c2w_rotation = np.asarray(camera["rotation"], dtype=np.float64)
    camera_center = np.asarray(camera["position"], dtype=np.float64)
    if c2w_rotation.shape != (3, 3):
        raise ValueError("camera rotation must be a 3x3 matrix")
    w2c_rotation = c2w_rotation.T
    w2c_translation = -w2c_rotation @ camera_center

    output_dir = Path(output_dir) if output_dir is not None else model_dir / "spatial_vivid_initial_camera"
    output_dir.mkdir(parents=True, exist_ok=True)
    intrinsic_path = output_dir / "initial_camera_intrinsic.txt"
    extrinsic_path = output_dir / "initial_camera_extrinsic.json"
    summary_path = output_dir / "initial_camera_summary.json"

    intrinsic_path.write_text(
        f"{camera_id} PINHOLE {effective_width} {effective_height} "
        f"{effective_fx:.10f} {effective_fy:.10f} {effective_cx:.10f} {effective_cy:.10f}\n",
        encoding="utf-8",
    )
    extrinsic_path.write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "position": w2c_translation.tolist(),
                        "rotation": w2c_rotation.tolist(),
                    }
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "image_name": camera["img_name"],
        "source_image": str(image_path),
        "original_width": original_width,
        "original_height": original_height,
        "effective_width": effective_width,
        "effective_height": effective_height,
        "camera_center": camera_center.tolist(),
        "world_to_camera_translation": w2c_translation.tolist(),
        "world_to_camera_rotation": w2c_rotation.tolist(),
        "intrinsic": {
            "fx": effective_fx,
            "fy": effective_fy,
            "cx": effective_cx,
            "cy": effective_cy,
        },
        "intrinsic_path": str(intrinsic_path),
        "extrinsic_path": str(extrinsic_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export the first training view as Spatial Vivid initial camera metadata."
    )
    parser.add_argument("model_dir", type=Path, help="trained 3DGS output directory")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="output directory (default: <model_dir>/spatial_vivid_initial_camera)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = export_initial_camera(args.model_dir, args.output_dir)
    print(
        f"Initial camera: {summary['image_name']} "
        f"({summary['effective_width']}x{summary['effective_height']})"
    )
    print(f"Intrinsic: {summary['intrinsic_path']}")
    print(f"Extrinsic: {summary['extrinsic_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
