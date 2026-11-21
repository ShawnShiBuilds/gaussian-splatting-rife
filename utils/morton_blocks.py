from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


DEFAULT_MORTON_BITS = 21
MAX_MORTON_BITS = 21


@dataclass(frozen=True)
class GaussianBlock:
    """A contiguous range in Morton-sorted Gaussian storage."""

    index: int
    begin: int
    end: int
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]

    @property
    def count(self) -> int:
        return self.end - self.begin

    def as_dict(self) -> Dict[str, object]:
        return {
            "block_index": self.index,
            "begin": self.begin,
            "end": self.end,
            "count": self.count,
            "aabb_min": list(self.aabb_min),
            "aabb_max": list(self.aabb_max),
        }


def spread_bits(values: np.ndarray, bits: int) -> np.ndarray:
    """Spread each low ``bits`` bit into every third bit position."""
    values = np.asarray(values, dtype=np.uint64)
    if bits <= 0 or bits > MAX_MORTON_BITS:
        raise ValueError(f"bits must be in [1, {MAX_MORTON_BITS}], got {bits}")
    result = np.zeros(values.shape, dtype=np.uint64)
    for bit in range(bits):
        result |= ((values >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit)
    return result


def morton_order(positions: np.ndarray, bits: int = DEFAULT_MORTON_BITS) -> Tuple[np.ndarray, Dict[str, object]]:
    """Return a stable Morton order for world-space positions.

    Positions are normalized to their observed bounding box and quantized
    independently on each axis. Points with the same Morton code retain their
    original order.
    """
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if not np.issubdtype(positions.dtype, np.number):
        raise ValueError("positions must contain numeric values")
    if bits <= 0 or bits > MAX_MORTON_BITS:
        raise ValueError(f"bits must be in [1, {MAX_MORTON_BITS}], got {bits}")
    if positions.shape[0] == 0:
        return np.empty(0, dtype=np.int64), {
            "gaussians": 0,
            "bits": bits,
            "bbox_min": [None, None, None],
            "bbox_max": [None, None, None],
            "unique_codes": 0,
        }

    xyz = positions.astype(np.float64, copy=False)
    if not np.all(np.isfinite(xyz)):
        raise ValueError("Gaussian positions contain NaN or infinity")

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
        "gaussians": int(xyz.shape[0]),
        "bits": int(bits),
        "bbox_min": [float(value) for value in bbox_min],
        "bbox_max": [float(value) for value in bbox_max],
        "unique_codes": int(np.unique(codes).size),
    }
    return order, report


def ellipsoid_axis_extents(
    scales: np.ndarray, rotations: np.ndarray
) -> np.ndarray:
    """Conservative per-axis world-space extents of oriented ellipsoids.

    ``scales`` are activated ellipsoid semi-axis lengths and ``rotations`` are
    xyzw quaternions. The returned shape is (N, 3); entry i is
    sqrt(C[i, i]), where C = R diag(s^2) R^T. Multiplying by sigma gives the
    support of the sigma-level ellipsoid on each world axis.
    """
    scales = np.asarray(scales, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    if scales.ndim != 2 or scales.shape[1] != 3:
        raise ValueError("scales must have shape (N, 3)")
    if rotations.ndim != 2 or rotations.shape[1] != 4:
        raise ValueError("rotations must have shape (N, 4)")
    if scales.shape[0] != rotations.shape[0]:
        raise ValueError("scales and rotations must contain the same number of rows")
    if scales.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    if not np.all(np.isfinite(scales)) or not np.all(np.isfinite(rotations)):
        raise ValueError("scales and rotations contain NaN or infinity")
    if np.any(scales < 0.0):
        raise ValueError("activated scales must be non-negative")

    norms = np.linalg.norm(rotations, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("rotation quaternions must be non-zero")
    q = rotations / norms[:, None]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Match utils.general_utils.build_rotation: quaternion layout is xyzw.
    rotation = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[:, 0, 1] = 2.0 * (x * y - w * z)
    rotation[:, 0, 2] = 2.0 * (x * z + w * y)
    rotation[:, 1, 0] = 2.0 * (x * y + w * z)
    rotation[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[:, 1, 2] = 2.0 * (y * z - w * x)
    rotation[:, 2, 0] = 2.0 * (x * z - w * y)
    rotation[:, 2, 1] = 2.0 * (y * z + w * x)
    rotation[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    scaled_rotation = rotation * (scales * scales)[:, None, :]
    covariance = scaled_rotation @ np.swapaxes(rotation, 1, 2)
    return np.sqrt(np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0.0))


def build_morton_blocks(
    positions: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    *,
    block_size: int,
    sigma: float = 3.0,
    bits: int = DEFAULT_MORTON_BITS,
) -> Tuple[List[GaussianBlock], np.ndarray, Dict[str, object]]:
    """Sort Gaussians by Morton code and build contiguous spatial blocks.

    Each block stores the conservative world-space AABB of its Gaussians,
    expanded by ``sigma`` ellipsoid-axis extents. The returned ``order`` maps
    sorted row -> original Gaussian index.
    """
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma must be finite and non-negative, got {sigma!r}")

    order, morton_report = morton_order(positions, bits)
    extents = ellipsoid_axis_extents(scales, rotations)
    centers = np.asarray(positions, dtype=np.float64)
    sorted_centers = centers[order]
    sorted_extents = extents[order] * float(sigma)

    blocks: List[GaussianBlock] = []
    for index, begin in enumerate(range(0, centers.shape[0], block_size)):
        end = min(begin + block_size, centers.shape[0])
        lower = np.min(sorted_centers[begin:end] - sorted_extents[begin:end], axis=0)
        upper = np.max(sorted_centers[begin:end] + sorted_extents[begin:end], axis=0)
        blocks.append(
            GaussianBlock(
                index=index,
                begin=begin,
                end=end,
                aabb_min=(float(lower[0]), float(lower[1]), float(lower[2])),
                aabb_max=(float(upper[0]), float(upper[1]), float(upper[2])),
            )
        )

    report: Dict[str, object] = {
        **morton_report,
        "block_size": block_size,
        "block_count": len(blocks),
        "sigma": float(sigma),
    }
    return blocks, order, report
