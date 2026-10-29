#!/usr/bin/env python3
"""Reorder 3D Gaussian Splats in a PLY file by a 3D Morton (Z-order) curve.

The tool is intentionally offline: it reads a trained 3DGS PLY file, computes a
Morton code from each Gaussian's world-space x/y/z position, and rewrites all
vertex rows in Morton order. All PLY vertex properties move together, so the
geometric and appearance data for each Gaussian remain on the same row.

Example:
    python tools/reorder_ply_morton.py point_cloud.ply --output point_cloud_morton.ply
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from plyfile import PlyData

DEFAULT_BITS = 21
MAX_BITS = 21


def spread_bits(values: np.ndarray, bits: int) -> np.ndarray:
    """Spread an integer's low ``bits`` bits into every third bit position."""
    values = np.asarray(values, dtype=np.uint64)
    if bits <= 0 or bits > MAX_BITS:
        raise ValueError(f"bits must be in [1, {MAX_BITS}], got {bits}")
    result = np.zeros(values.shape, dtype=np.uint64)
    for bit in range(bits):
        result |= ((values >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit)
    return result


def morton_order(positions: np.ndarray, bits: int = DEFAULT_BITS) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute a stable vertex order from quantized 3D positions.

    Positions are normalized independently per axis to the observed bounding
    box, quantized to ``2**bits - 1`` levels, and interleaved as x/y/z bits.
    The returned order is stable, so points with identical codes retain their
    original relative order.
    """
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if not np.issubdtype(positions.dtype, np.number):
        raise ValueError("positions must contain numeric values")
    if bits <= 0 or bits > MAX_BITS:
        raise ValueError(f"bits must be in [1, {MAX_BITS}], got {bits}")
    if positions.shape[0] == 0:
        return np.empty(0, dtype=np.int64), {
            "points": 0,
            "bits": bits,
            "bbox_min": [None, None, None],
            "bbox_max": [None, None, None],
            "unique_codes": 0,
        }

    xyz = positions.astype(np.float64, copy=False)
    if not np.all(np.isfinite(xyz)):
        raise ValueError("x/y/z positions contain NaN or infinity")

    bbox_min = np.min(xyz, axis=0)
    bbox_max = np.max(xyz, axis=0)
    extent = bbox_max - bbox_min
    safe_extent = np.where(extent > 0.0, extent, 1.0)
    normalized = (xyz - bbox_min) / safe_extent
    levels = np.uint64(1) << np.uint64(bits)
    quantized = np.rint(normalized * np.float64(levels - np.uint64(1)))
    quantized = np.clip(quantized, 0.0, np.float64(levels - np.uint64(1)))
    quantized = quantized.astype(np.uint64)

    codes = (
        spread_bits(quantized[:, 0], bits)
        | (spread_bits(quantized[:, 1], bits) << np.uint64(1))
        | (spread_bits(quantized[:, 2], bits) << np.uint64(2))
    )
    order = np.argsort(codes, kind="stable")
    report = {
        "points": int(xyz.shape[0]),
        "bits": int(bits),
        "bbox_min": [float(value) for value in bbox_min],
        "bbox_max": [float(value) for value in bbox_max],
        "unique_codes": int(np.unique(codes).size),
    }
    return order, report


def _vertex_element(ply: PlyData) -> Tuple[int, Any]:
    for index, element in enumerate(ply.elements):
        if element.name == "vertex":
            return index, element
    raise ValueError("PLY file has no 'vertex' element")


def _same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left.resolve(strict=False))) == os.path.normcase(
        str(right.resolve(strict=False))
    )


def reorder_ply_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    bits: int = DEFAULT_BITS,
    in_place: bool = False,
    backup_path: Path | str | None = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Reorder a PLY file and write it atomically.

    The source format (ASCII/binary, byte order), header comments, and every
    vertex property are preserved. Only the row order of the vertex element
    changes. Non-vertex elements, if present, are copied unchanged.
    """
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"input PLY does not exist: {input_path}")

    if in_place:
        output_path = input_path
    elif output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_morton{input_path.suffix}")
    else:
        output_path = Path(output_path)
    output_path = Path(output_path)

    if _same_path(input_path, output_path) and not in_place:
        raise ValueError("output path equals input path; use --in-place for replacement")

    if output_path.exists() and not overwrite and not in_place:
        raise FileExistsError(f"output already exists: {output_path}; use --overwrite to replace it")

    backup_path = Path(backup_path) if backup_path is not None else None
    if backup_path is not None and _same_path(input_path, backup_path):
        raise ValueError("backup path must differ from the input path")
    if backup_path is not None and backup_path.exists() and not overwrite:
        raise FileExistsError(
            f"backup already exists: {backup_path}; move it or use --overwrite to replace it"
        )

    started = time.perf_counter()
    ply = PlyData.read(str(input_path))
    _, vertex = _vertex_element(ply)

    missing_fields = [name for name in ("x", "y", "z") if name not in vertex.data.dtype.names]
    if missing_fields:
        raise ValueError(f"vertex element is missing position fields: {', '.join(missing_fields)}")

    positions = np.column_stack(
        (
            np.asarray(vertex.data["x"]),
            np.asarray(vertex.data["y"]),
            np.asarray(vertex.data["z"]),
        )
    )
    order, order_report = morton_order(positions, bits=bits)
    vertex.data = vertex.data[order]
    reordered = PlyData(
        ply.elements,
        text=ply.text,
        byte_order=ply.byte_order,
        comments=ply.comments,
        obj_info=ply.obj_info,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        reordered.write(str(temporary_path))
        if backup_path is not None:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_path, backup_path)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    elapsed = time.perf_counter() - started
    report: Dict[str, Any] = {
        "input": str(input_path),
        "output": str(output_path),
        "in_place": bool(in_place),
        "backup": str(backup_path) if backup_path is not None else None,
        "format": "ascii" if ply.text else "binary",
        "elapsed_seconds": round(elapsed, 6),
        **order_report,
    }
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reorder 3DGS Gaussians in a PLY file by world-space Morton code."
    )
    parser.add_argument("input", type=Path, help="input trained 3DGS PLY file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="output PLY path (default: <input>_morton.ply)"
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=DEFAULT_BITS,
        help="quantization bits per axis, 1-21 (default: 21; uses at most 63 code bits)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="replace the input file atomically; implies overwriting the output",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="copy the original file here before an --in-place replacement",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing output or backup file"
    )
    parser.add_argument("--report", type=Path, help="write the JSON summary to this path")
    parser.add_argument("--quiet", action="store_true", help="suppress the human-readable summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = reorder_ply_file(
        args.input,
        args.output,
        bits=args.bits,
        in_place=args.in_place,
        backup_path=args.backup,
        overwrite=args.overwrite,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if not args.quiet:
        moved_hint = "order changed for spatial locality" if report["points"] > 1 else "single point"
        print(
            f"Reordered {report['points']:,} Gaussians with {report['bits']} bits/axis "
            f"in {report['elapsed_seconds']:.3f}s: {report['input']} -> {report['output']} ({moved_hint})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
