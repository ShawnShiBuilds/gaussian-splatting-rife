#!/usr/bin/env python3
"""Measure overlap between center-only AABBs of Morton-sorted 3DGS blocks.

The analysis is deliberately geometry-only: each block's AABB is computed from
its Gaussian centers, not from ellipsoid support or projected footprints. This
isolates the spatial locality of the 1D Morton row ranges from rasterization
effects.

Default block sizes are every power of two from 2048 through 2097152.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.morton_blocks import DEFAULT_MORTON_BITS, morton_order


DEFAULT_BLOCK_SIZES: Tuple[int, ...] = tuple(2**power for power in range(11, 22))


@dataclass(frozen=True)
class CenterBlock:
    """A contiguous range of Morton-sorted Gaussians and its center AABB."""

    index: int
    begin: int
    end: int
    lower: Tuple[float, float, float]
    upper: Tuple[float, float, float]

    @property
    def count(self) -> int:
        return self.end - self.begin

    def as_dict(self) -> Dict[str, object]:
        return {
            "block_index": self.index,
            "begin": self.begin,
            "end": self.end,
            "count": self.count,
            "aabb_min": list(self.lower),
            "aabb_max": list(self.upper),
        }


def _vertex_element(ply: PlyData):
    for element in ply.elements:
        if element.name == "vertex":
            return element
    raise ValueError("PLY file has no vertex element")


def read_gaussian_centers(ply_path: Path) -> np.ndarray:
    """Read x/y/z Gaussian centers from a 3DGS PLY file."""
    ply = PlyData.read(str(ply_path))
    vertex = _vertex_element(ply)
    names = set(vertex.data.dtype.names or ())
    missing = [name for name in ("x", "y", "z") if name not in names]
    if missing:
        raise ValueError(f"PLY vertex is missing center fields: {missing}")
    positions = np.column_stack(
        (
            np.asarray(vertex.data["x"], dtype=np.float64),
            np.asarray(vertex.data["y"], dtype=np.float64),
            np.asarray(vertex.data["z"], dtype=np.float64),
        )
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("failed to read (N, 3) Gaussian centers")
    if positions.shape[0] == 0:
        raise ValueError("PLY contains no Gaussians")
    if not np.all(np.isfinite(positions)):
        raise ValueError("Gaussian centers contain NaN or infinity")
    return positions


def parse_block_sizes(values: Sequence[int], gaussian_count: int) -> List[int]:
    """Validate requested block sizes and return them in ascending order."""
    if not values:
        raise ValueError("at least one block size is required")
    if gaussian_count <= 0:
        raise ValueError("Gaussian count must be positive")
    parsed = [int(value) for value in values]
    invalid = [value for value in parsed if value <= 0 or value > gaussian_count]
    if invalid:
        raise ValueError(
            f"block sizes must be in [1, {gaussian_count}], got {invalid[:10]}"
        )
    return sorted(set(parsed))


def build_center_blocks(
    positions: np.ndarray, block_size: int, *, bits: int = DEFAULT_MORTON_BITS
) -> Tuple[List[CenterBlock], Dict[str, object]]:
    """Build fixed-size center AABBs in stable Morton order."""
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")

    order, report = morton_order(positions, bits=bits)
    sorted_positions = np.ascontiguousarray(positions[order])
    blocks: List[CenterBlock] = []
    for index, begin in enumerate(range(0, sorted_positions.shape[0], block_size)):
        end = min(begin + block_size, sorted_positions.shape[0])
        lower = np.min(sorted_positions[begin:end], axis=0)
        upper = np.max(sorted_positions[begin:end], axis=0)
        blocks.append(
            CenterBlock(
                index=index,
                begin=begin,
                end=end,
                lower=(float(lower[0]), float(lower[1]), float(lower[2])),
                upper=(float(upper[0]), float(upper[1]), float(upper[2])),
            )
        )
    return blocks, report


def _aabb_arrays(blocks: Sequence[CenterBlock]) -> Tuple[np.ndarray, np.ndarray]:
    lower = np.asarray([block.lower for block in blocks], dtype=np.float64)
    upper = np.asarray([block.upper for block in blocks], dtype=np.float64)
    return lower, upper


def block_volumes(blocks: Sequence[CenterBlock]) -> np.ndarray:
    lower, upper = _aabb_arrays(blocks)
    extents = np.maximum(upper - lower, 0.0)
    return np.prod(extents, axis=1)


def overlap_statistics(blocks: Sequence[CenterBlock]) -> Dict[str, object]:
    """Compute pairwise AABB overlap metrics for center-only Morton blocks.

    All ratios use pairwise intersection volumes and therefore measure duplicated
    spatial coverage between block AABBs. Higher-order intersections are not
    double-counted beyond their pairwise contributions; this is intentional
    because pairwise overlap is the relevant signal for block-level culling.
    """
    count = len(blocks)
    if count == 0:
        raise ValueError("cannot compute overlap for zero blocks")

    lower, upper = _aabb_arrays(blocks)
    volumes = block_volumes(blocks)
    if np.any(volumes <= 0.0):
        # Degenerate flat blocks still participate in overlap counting, but a
        # zero volume makes volume ratios undefined. Report them separately.
        zero_volume_count = int(np.count_nonzero(volumes <= 0.0))
    else:
        zero_volume_count = 0

    partner_counts = np.zeros(count, dtype=np.int64)
    overlap_volumes = np.zeros(count, dtype=np.float64)
    overlapping_pairs = 0
    pair_overlap_volume_sum = 0.0
    max_pair_overlap_ratio = 0.0
    strongest_pair: Tuple[int, int] | None = None

    for first in range(count):
        if first + 1 >= count:
            break
        second_indices = np.arange(first + 1, count)
        overlap_lower = np.maximum(lower[first], lower[second_indices])
        overlap_upper = np.minimum(upper[first], upper[second_indices])
        widths = np.maximum(overlap_upper - overlap_lower, 0.0)
        overlaps = np.all(widths > 0.0, axis=1)
        pair_volumes = np.prod(widths[overlaps], axis=1)
        selected_second = second_indices[overlaps]

        if selected_second.size:
            overlapping_pairs += int(selected_second.size)
            pair_overlap_volume_sum += float(pair_volumes.sum())
            partner_counts[first] += selected_second.size
            partner_counts[selected_second] += 1
            overlap_volumes[first] += pair_volumes.sum()
            np.add.at(overlap_volumes, selected_second, pair_volumes)

            ratios = pair_volumes / np.minimum(
                volumes[first], volumes[selected_second]
            )
            local_max_index = int(np.argmax(ratios))
            local_max = float(ratios[local_max_index])
            if local_max > max_pair_overlap_ratio:
                max_pair_overlap_ratio = local_max
                strongest_pair = (
                    first,
                    int(selected_second[local_max_index]),
                )

    total_volume = float(volumes.sum())
    block_overlap_ratios = np.divide(
        overlap_volumes,
        volumes,
        out=np.zeros_like(overlap_volumes),
        where=volumes > 0.0,
    )
    overlapping_block_count = int(np.count_nonzero(partner_counts > 0))
    possible_pairs = count * (count - 1) // 2

    return {
        "block_count": count,
        "zero_volume_block_count": zero_volume_count,
        "possible_pairs": possible_pairs,
        "overlapping_pair_count": overlapping_pairs,
        "overlapping_pair_ratio": (
            overlapping_pairs / possible_pairs if possible_pairs else 0.0
        ),
        "overlapping_block_count": overlapping_block_count,
        "overlapping_block_ratio": overlapping_block_count / count,
        "mean_overlap_partner_count": float(partner_counts.mean()),
        "max_overlap_partner_count": int(partner_counts.max()),
        "total_block_volume": total_volume,
        "pairwise_overlap_volume": float(pair_overlap_volume_sum),
        "pairwise_overlap_volume_ratio": (
            pair_overlap_volume_sum / total_volume if total_volume > 0.0 else 0.0
        ),
        "mean_block_overlap_ratio": float(block_overlap_ratios.mean()),
        "max_block_overlap_ratio": float(block_overlap_ratios.max()),
        "max_pair_overlap_ratio": max_pair_overlap_ratio,
        "strongest_pair": strongest_pair,
    }


def _write_summary_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    fieldnames = [
        "block_size",
        "block_count",
        "zero_volume_block_count",
        "possible_pairs",
        "overlapping_pair_count",
        "overlapping_pair_ratio",
        "overlapping_block_count",
        "overlapping_block_ratio",
        "mean_overlap_partner_count",
        "max_overlap_partner_count",
        "total_block_volume",
        "pairwise_overlap_volume",
        "pairwise_overlap_volume_ratio",
        "mean_block_overlap_ratio",
        "max_block_overlap_ratio",
        "max_pair_overlap_ratio",
        "strongest_pair",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_block_csv(path: Path, block_size: int, blocks: Sequence[CenterBlock]) -> None:
    lower, upper = _aabb_arrays(blocks)
    volumes = block_volumes(blocks)
    # Recompute partner counts and overlap sums to keep the per-block export
    # independent from the summary function's internal arrays.
    count = len(blocks)
    partner_counts = np.zeros(count, dtype=np.int64)
    overlap_sums = np.zeros(count, dtype=np.float64)
    strongest_partners = [-1] * count
    strongest_volumes = [0.0] * count

    for first in range(count):
        if first + 1 >= count:
            break
        second_indices = np.arange(first + 1, count)
        overlap_lower = np.maximum(lower[first], lower[second_indices])
        overlap_upper = np.minimum(upper[first], upper[second_indices])
        widths = np.maximum(overlap_upper - overlap_lower, 0.0)
        overlaps = np.all(widths > 0.0, axis=1)
        selected_second = second_indices[overlaps]
        pair_volumes = np.prod(widths[overlaps], axis=1)
        if selected_second.size:
            partner_counts[first] += selected_second.size
            partner_counts[selected_second] += 1
            overlap_sums[first] += pair_volumes.sum()
            np.add.at(overlap_sums, selected_second, pair_volumes)
            strongest_local = int(np.argmax(pair_volumes))
            if pair_volumes[strongest_local] > strongest_volumes[first]:
                strongest_volumes[first] = float(pair_volumes[strongest_local])
                strongest_partners[first] = int(selected_second[strongest_local])
            for local_index, second in enumerate(selected_second):
                if pair_volumes[local_index] > strongest_volumes[second]:
                    strongest_volumes[second] = float(pair_volumes[local_index])
                    strongest_partners[second] = first

    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "block_index",
                "begin",
                "end",
                "gaussian_count",
                "aabb_min_x",
                "aabb_min_y",
                "aabb_min_z",
                "aabb_max_x",
                "aabb_max_y",
                "aabb_max_z",
                "volume",
                "overlap_partner_count",
                "overlap_volume",
                "overlap_ratio",
                "strongest_partner_index",
                "strongest_partner_overlap_volume",
            ]
        )
        for block in blocks:
            index = block.index
            ratio = overlap_sums[index] / volumes[index] if volumes[index] > 0 else 0.0
            writer.writerow(
                [
                    index,
                    block.begin,
                    block.end,
                    block.count,
                    *block.lower,
                    *block.upper,
                    volumes[index],
                    partner_counts[index],
                    overlap_sums[index],
                    ratio,
                    strongest_partners[index],
                    strongest_volumes[index],
                ]
            )


def analyze_ply(
    ply_path: Path,
    block_sizes: Sequence[int],
    output_dir: Path,
    *,
    bits: int = DEFAULT_MORTON_BITS,
) -> Dict[str, object]:
    """Run the overlap analysis for one PLY and return the manifest."""
    ply_path = ply_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    positions = read_gaussian_centers(ply_path)
    gaussian_count = int(positions.shape[0])
    sizes = parse_block_sizes(block_sizes, gaussian_count)
    print(f"Loaded {gaussian_count:,} Gaussian centers from {ply_path}")

    rows: List[Dict[str, object]] = []
    block_csv_paths: Dict[str, str] = {}
    for block_size in sizes:
        blocks, morton_report = build_center_blocks(positions, block_size, bits=bits)
        statistics = overlap_statistics(blocks)
        row = {
            "block_size": block_size,
            **statistics,
        }
        rows.append(row)
        block_csv = output_dir / f"blocks_{block_size}.csv"
        _write_block_csv(block_csv, block_size, blocks)
        block_csv_paths[str(block_size)] = str(block_csv)
        print(
            f"block_size={block_size:,}: blocks={statistics['block_count']:,}, "
            f"overlap_pairs={statistics['overlapping_pair_count']:,}/"
            f"{statistics['possible_pairs']:,}, "
            f"mean_partners={statistics['mean_overlap_partner_count']:.2f}, "
            f"max_partners={statistics['max_overlap_partner_count']:,}, "
            f"pair_volume_ratio={statistics['pairwise_overlap_volume_ratio']:.3%}"
        )

    summary_csv = output_dir / "summary.csv"
    _write_summary_csv(summary_csv, rows)
    manifest = {
        "schema_version": 1,
        "ply_path": str(ply_path),
        "gaussian_count": gaussian_count,
        "morton_bits": bits,
        "block_sizes": sizes,
        "aabb_definition": "Gaussian centers only; no ellipsoid sigma expansion",
        "overlap_definition": {
            "pair_metric": "strict positive-volume AABB intersection",
            "pair_volume_ratio": "sum(pair overlap volumes) / sum(block volumes)",
            "block_overlap_ratio": "sum(pair overlaps involving block) / block volume",
            "partner_count": "number of other blocks with positive-volume overlap",
            "note": "Pairwise metrics intentionally do not collapse higher-order intersections.",
        },
        **morton_report,
        "summary_csv": str(summary_csv),
        "block_csvs": block_csv_paths,
        "results": rows,
    }
    with (output_dir / "overlap_report.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f"Wrote summary to {summary_csv}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze center-AABB overlap of Morton blocks")
    parser.add_argument("ply_path", type=Path, help="trained 3DGS point_cloud.ply")
    parser.add_argument(
        "--block_sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_BLOCK_SIZES),
        help="Gaussians per block (default: every power of two from 2048 to 2097152)",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--morton_bits", type=int, default=DEFAULT_MORTON_BITS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    analyze_ply(
        args.ply_path,
        args.block_sizes,
        args.output_dir,
        bits=args.morton_bits,
    )


if __name__ == "__main__":
    main()
