"""
3DGS Ray Tracing Intersection Simulator
========================================
Compares two intersection backends for 3D Gaussian Splatting ray tracing:
  - Backend A (AABB-RTCore): AABB + 14-face bounding mesh + RT Core triangle intersection
  - Backend B (GaussRT-Core): Hardware-native analytic ray-Gaussian intersection

Both backends share the same BVH, rays, and scene for fair comparison.
"""

import numpy as np
import struct
import os
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum

# ─── Constants ───
TAU = 3.0          # 3-sigma cutoff threshold
TAU_SQ = TAU * TAU  # 9.0
SQRT3 = 1.7320508075688772

# ─── FLOP accounting constants ───
FLOP_RAY_AABB = 12         # slab method, 3 axes × (2 cmp + 2 ops)
FLOP_RAY_TRIANGLE = 46     # Moller-Trumbore algorithm
FLOP_DENSITY_EVAL = 20     # alpha * exp(-0.5 * x^T Sigma^{-1} x)
NUM_MESH_FACES = 14        # 14-face bounding mesh (3DGRT approach)
FLOP_RAY_GAUSSIAN_ANALYTIC = 41  # analytic quadratic solve


class BackendType(Enum):
    AABB_RTCORE = "AABB-RTCore"       # Route A: 14-triangle mesh
    GAUSS_RTCORE = "GaussRT-Core"     # Route B: analytic Gaussian


@dataclass
class Gaussian:
    """Single 3D Gaussian splat primitive."""
    center: np.ndarray        # (3,) mean position
    scale: np.ndarray         # (3,) scaling factors (before activation: log-space)
    rotation: np.ndarray      # (4,) quaternion (w, x, y, z)
    opacity: float            # scalar opacity
    sigma_inv: Optional[np.ndarray] = None  # (3,3) precomputed inverse covariance
    aabb_min: Optional[np.ndarray] = None   # (3,) AABB min corner
    aabb_max: Optional[np.ndarray] = None   # (3,) AABB max corner
    mesh_triangles: Optional[List] = None   # 14 triangles for bounding mesh
    sh_dc: Optional[np.ndarray] = None      # (3,) DC spherical harmonic color

    def compute_derived(self):
        """Precompute sigma_inv and AABB from scale/rotation."""
        # Build rotation matrix from quaternion
        w, x, y, z = self.rotation / (np.linalg.norm(self.rotation) + 1e-12)
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
            [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
        ])
        S = np.diag(self.scale)
        L = R @ S
        sigma = L @ L.T                     # 3x3 covariance
        self.sigma_inv = np.linalg.inv(sigma + 1e-8 * np.eye(3))

        # AABB: 3-sigma extent along each axis
        # Eigenvalues of sigma give the variance along principal axes
        eigvals = np.linalg.eigvalsh(sigma)
        extents = TAU * np.sqrt(np.maximum(eigvals, 1e-12))
        # Conservative AABB: use max extent in each axis direction
        # More precise: transform unit sphere through sigma
        # AABB = center ± sqrt(diag(sigma)) * TAU
        diag_extents = TAU * np.sqrt(np.maximum(np.diag(sigma), 1e-12))
        self.aabb_min = self.center - diag_extents
        self.aabb_max = self.center + diag_extents

        # Build 14-face bounding mesh (approximation of 3DGRT's approach)
        self.mesh_triangles = self._build_14face_mesh(diag_extents)

    def _build_14face_mesh(self, extents: np.ndarray) -> List[np.ndarray]:
        """Build a 14-face bounding mesh around the Gaussian center.

        Uses an octahedron + cube hybrid (14 faces = 8 triangle + 6 quad=12 tri).
        This approximates 3DGRT's bounding mesh approach.
        Each triangle is (v0, v1, v2) where vi are 3D vertices.
        """
        cx, cy, cz = self.center
        ex, ey, ez = extents

        # Octahedron vertices (6 vertices)
        oct_verts = np.array([
            [cx + ex, cy, cz], [cx - ex, cy, cz],   # ±X
            [cx, cy + ey, cz], [cx, cy - ey, cz],   # ±Y
            [cx, cy, cz + ez], [cx, cy, cz - ez],   # ±Z
        ])

        # Octahedron faces (8 triangles)
        oct_faces = [
            (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),  # top half
            (0, 4, 2), (2, 4, 1), (1, 4, 3), (3, 4, 0),  # -- wait, let's do bottom
        ]
        # Correct octahedron: 8 faces connecting top and bottom
        oct_faces = [
            (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),  # +Z apex
            (0, 5, 2), (2, 5, 1), (1, 5, 3), (3, 5, 0),  # -Z apex
        ]
        triangles = [(oct_verts[a], oct_verts[b], oct_verts[c]) for a, b, c in oct_faces]

        # Cube faces (6 quads = 12 triangles) to fill gaps
        cube_verts = np.array([
            [cx + ex, cy + ey, cz + ez], [cx - ex, cy + ey, cz + ez],
            [cx - ex, cy - ey, cz + ez], [cx + ex, cy - ey, cz + ez],
            [cx + ex, cy + ey, cz - ez], [cx - ex, cy + ey, cz - ez],
            [cx - ex, cy - ey, cz - ez], [cx + ex, cy - ey, cz - ez],
        ])
        cube_faces = [
            (0, 1, 2), (0, 2, 3),   # +Z face
            (4, 6, 5), (4, 7, 6),   # -Z face
            (0, 3, 7), (0, 7, 4),   # +X face
            (1, 5, 6), (1, 6, 2),   # -X face
            (0, 4, 5), (0, 5, 1),   # +Y face
            (3, 2, 6), (3, 6, 7),   # -Y face
        ]
        triangles += [(cube_verts[a], cube_verts[b], cube_verts[c]) for a, b, c in cube_faces]

        return triangles[:14]  # Use exactly 14 faces like 3DGRT


@dataclass
class Ray:
    """A single ray."""
    origin: np.ndarray     # (3,)
    direction: np.ndarray  # (3,) normalized
    t_min: float = 0.0
    t_max: float = 1e30


@dataclass
class HitResult:
    """Intersection result."""
    hit: bool = False
    t: float = 0.0
    density: float = 0.0
    gaussian_index: int = -1
    flops: int = 0           # FLOPs consumed by this intersection test
    bytes_loaded: int = 0    # bytes loaded from memory
    triangles_tested: int = 0
    false_positive: bool = False  # AABB/mesh hit but Gaussian density < threshold


@dataclass
class SceneStats:
    """Aggregated statistics for a scene."""
    total_rays: int = 0
    total_flops: int = 0
    total_bytes: int = 0
    total_hits: int = 0
    total_false_positives: int = 0
    total_triangles_tested: int = 0
    total_aabb_tests: int = 0
    total_gaussian_tests: int = 0

    @property
    def avg_flops_per_ray(self):
        return self.total_flops / max(self.total_rays, 1)

    @property
    def avg_bytes_per_ray(self):
        return self.total_bytes / max(self.total_rays, 1)

    @property
    def false_positive_rate(self):
        return self.total_false_positives / max(self.total_aabb_tests, 1)

    @property
    def hit_rate(self):
        return self.total_hits / max(self.total_gaussian_tests, 1)


def load_ply_gaussians(ply_path: str, max_gaussians: int = -1) -> List[Gaussian]:
    """Load Gaussian primitives from a PLY file.

    Reads the 3DGS PLY format with fields:
    x, y, z, nx, ny, nz, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3
    """
    with open(ply_path, 'rb') as f:
        header = b''
        while True:
            line = f.readline()
            header += line
            if b'element vertex' in line:
                parts = line.split()
                num_vertices = int(parts[2])
            if b'end_header' in line:
                break

        if max_gaussians > 0:
            num_vertices = min(num_vertices, max_gaussians)

        # Parse property list from header
        properties = []
        for line in header.split(b'\n'):
            if line.startswith(b'property'):
                parts = line.split()
                prop_type = parts[1].decode()
                prop_name = parts[2].decode()
                properties.append((prop_type, prop_name))

        type_sizes = {'float': 4, 'uchar': 1, 'int': 4, 'double': 8}
        struct_formats = {'float': 'f', 'uchar': 'B', 'int': 'i', 'double': 'd'}

        # Build struct format for one vertex
        fmt_parts = []
        vertex_size = 0
        for ptype, pname in properties:
            fmt_parts.append(struct_formats[ptype])
            vertex_size += type_sizes[ptype]
        vertex_fmt = '<' + ''.join(fmt_parts)

        gaussians = []
        for i in range(num_vertices):
            data = f.read(vertex_size)
            values = struct.unpack(vertex_fmt, data)
            prop_map = {properties[j][1]: values[j] for j in range(len(properties))}

            g = Gaussian(
                center=np.array([prop_map['x'], prop_map['y'], prop_map['z']], dtype=np.float64),
                scale=np.exp(np.array([prop_map['scale_0'], prop_map['scale_1'], prop_map['scale_2']], dtype=np.float64)),
                rotation=np.array([prop_map['rot_0'], prop_map['rot_1'], prop_map['rot_2'], prop_map['rot_3']], dtype=np.float64),
                opacity=1.0 / (1.0 + np.exp(-prop_map['opacity'])),
                sh_dc=np.array([prop_map.get('f_dc_0', 0), prop_map.get('f_dc_1', 0), prop_map.get('f_dc_2', 0)], dtype=np.float64),
            )
            g.compute_derived()
            gaussians.append(g)

    return gaussians
