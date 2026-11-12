"""
BVH Builder - shared BVH for both intersection backends.
Builds a SAH (Surface Area Heuristic) BVH over Gaussian AABBs.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from intersection_simulator import Gaussian, Ray, HitResult, FLOP_RAY_AABB, TAU


@dataclass
class BVHNode:
    """BVH node (binary tree)."""
    aabb_min: np.ndarray     # (3,)
    aabb_max: np.ndarray     # (3,)
    left: Optional['BVHNode'] = None
    right: Optional['BVHNode'] = None
    leaf_indices: Optional[List[int]] = None  # Gaussian indices if leaf
    depth: int = 0

    @property
    def is_leaf(self):
        return self.leaf_indices is not None

    def surface_area(self):
        d = self.aabb_max - self.aabb_min
        return 2.0 * (d[0] * d[1] + d[1] * d[2] + d[0] * d[2])


class BVHBuilder:
    """SAH-based BVH builder for Gaussian primitives."""

    def __init__(self, max_leaf_size: int = 4, num_bins: int = 16):
        self.max_leaf_size = max_leaf_size
        self.num_bins = num_bins

    def build(self, gaussians: List[Gaussian]) -> BVHNode:
        indices = list(range(len(gaussians)))
        aabbs = [(g.aabb_min.copy(), g.aabb_max.copy()) for g in gaussians]
        return self._recursive_build(indices, aabbs, gaussians, 0)

    def _recursive_build(self, indices: List[int], aabbs, gaussians, depth) -> BVHNode:
        # Compute node AABB
        aabb_min = np.min([aabbs[i][0] for i in indices], axis=0)
        aabb_max = np.max([aabbs[i][1] for i in indices], axis=0)

        if len(indices) <= self.max_leaf_size:
            return BVHNode(aabb_min, aabb_max, leaf_indices=indices, depth=depth)

        # SAH: find best split
        best_cost = float('inf')
        best_axis = -1
        best_split = -1
        best_left_idx = None
        best_right_idx = None

        for axis in range(3):
            # Sort by centroid along this axis
            centroids = [(i, 0.5 * (aabbs[i][0][axis] + aabbs[i][1][axis])) for i in indices]
            centroids.sort(key=lambda x: x[1])

            # Binned SAH
            min_c = centroids[0][1]
            max_c = centroids[-1][1]
            if max_c - min_c < 1e-12:
                continue

            bins = [[] for _ in range(self.num_bins)]
            for idx, c in centroids:
                b = min(int((c - min_c) / (max_c - min_c) * self.num_bins), self.num_bins - 1)
                bins[b].append(idx)

            # Evaluate splits
            for split_bin in range(1, self.num_bins):
                left_idx = [i for b in range(split_bin) for i in bins[b]]
                right_idx = [i for b in range(split_bin, self.num_bins) for i in bins[b]]
                if not left_idx or not right_idx:
                    continue

                left_min = np.min([aabbs[i][0] for i in left_idx], axis=0)
                left_max = np.max([aabbs[i][1] for i in left_idx], axis=0)
                right_min = np.min([aabbs[i][0] for i in right_idx], axis=0)
                right_max = np.max([aabbs[i][1] for i in right_idx], axis=0)

                d_l = left_max - left_min
                d_r = right_max - right_min
                sa_l = 2.0 * (d_l[0]*d_l[1] + d_l[1]*d_l[2] + d_l[0]*d_l[2])
                sa_r = 2.0 * (d_r[0]*d_r[1] + d_r[1]*d_r[2] + d_r[0]*d_r[2])

                cost = sa_l * len(left_idx) + sa_r * len(right_idx)
                if cost < best_cost:
                    best_cost = cost
                    best_axis = axis
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_axis == -1 or best_left_idx is None:
            # Fallback: split in half
            mid = len(indices) // 2
            best_left_idx = indices[:mid]
            best_right_idx = indices[mid:]

        left_child = self._recursive_build(best_left_idx, aabbs, gaussians, depth + 1)
        right_child = self._recursive_build(best_right_idx, aabbs, gaussians, depth + 1)

        return BVHNode(aabb_min, aabb_max, left=left_child, right=right_child, depth=depth)

    def count_nodes(self, node: BVHNode) -> int:
        if node.is_leaf:
            return 1
        return 1 + self.count_nodes(node.left) + self.count_nodes(node.right)

    def max_depth(self, node: BVHNode) -> int:
        if node.is_leaf:
            return node.depth
        return max(self.max_depth(node.left), self.max_depth(node.right))


def ray_aabb_intersect(ray: Ray, aabb_min: np.ndarray, aabb_max: np.ndarray) -> Tuple[bool, float, float]:
    """Slab method ray-AABB intersection. Returns (hit, t_near, t_far).

    Cost: ~12 FLOPs (3 axes × 4 ops: 2 sub, 1 div, 1 comparison)
    """
    t_near = ray.t_min
    t_far = ray.t_max

    for i in range(3):
        if abs(ray.direction[i]) < 1e-12:
            if ray.origin[i] < aabb_min[i] or ray.origin[i] > aabb_max[i]:
                return False, 0, 0
        else:
            inv_d = 1.0 / ray.direction[i]
            t1 = (aabb_min[i] - ray.origin[i]) * inv_d
            t2 = (aabb_max[i] - ray.origin[i]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)
            if t_near > t_far:
                return False, 0, 0

    return True, t_near, t_far


def ray_triangle_intersect(ray: Ray, v0, v1, v2) -> Tuple[bool, float]:
    """Moller-Trumbore ray-triangle intersection.

    Cost: ~46 FLOPs (2 edge sub, 2 cross, 3 dot, 2 sub, 1 div, 2 mul, comparisons)
    Returns (hit, t)
    """
    epsilon = 1e-10
    edge1 = v1 - v0       # 3 sub
    edge2 = v2 - v0       # 3 sub
    h = np.cross(ray.direction, edge2)  # 9 mul + 3 sub = 12
    a = np.dot(edge1, h)  # 3 mul + 2 add = 5
    if -epsilon < a < epsilon:
        return False, 0
    f = 1.0 / a           # 1 div
    s = ray.origin - v0   # 3 sub
    u = f * np.dot(s, h)  # 3 mul + 2 add + 1 mul = 6
    if u < 0 or u > 1:
        return False, 0
    q = np.cross(s, edge1)  # 9 mul + 3 sub = 12
    v = f * np.dot(ray.direction, q)  # 3 mul + 2 add + 1 mul = 6
    if v < 0 or u + v > 1:
        return False, 0
    t = f * np.dot(edge2, q)  # 3 mul + 2 add + 1 mul = 6
    if t > epsilon:
        return True, t
    return False, 0

