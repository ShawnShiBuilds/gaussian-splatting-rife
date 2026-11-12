"""
Intersection Backends - two pluggable implementations that share the same BVH.
Backend A: AABB + 14-triangle bounding mesh (mimics 3DGRT / RT Core triangle path)
Backend B: Analytic ray-Gaussian intersection (mimics hardware-native GaussRT-Core)
"""

import numpy as np
from typing import List, Tuple
from intersection_simulator import (
    Gaussian, Ray, HitResult, SceneStats,
    FLOP_RAY_AABB, FLOP_RAY_TRIANGLE, FLOP_DENSITY_EVAL,
    NUM_MESH_FACES, FLOP_RAY_GAUSSIAN_ANALYTIC, TAU, TAU_SQ
)
from bvh_builder import BVHNode, ray_aabb_intersect, ray_triangle_intersect

# ─── Data sizes (in bytes, float32) ───
# Backend A stores: AABB(6 floats) + 14 triangles(14×3 vertices×3 coords=126 floats) + density params(10 floats)
FLOAT_SIZE = 4
BACKEND_A_BYTES_PER_GAUSSIAN = (6 + NUM_MESH_FACES * 3 * 3 + 10) * FLOAT_SIZE  # 142 × 4 = 568 bytes
# Backend B stores: center(3) + sigma_inv_upper(6) + opacity(1) = 10 floats
BACKEND_B_BYTES_PER_GAUSSIAN = 10 * FLOAT_SIZE  # 40 bytes
# BVH node: AABB(6 floats) + child pointers(2 ints)
BYTES_PER_BVH_NODE = (6 * FLOAT_SIZE + 2 * 4)


class AABBRTCoreBackend:
    """Backend A: AABB + 14-face bounding mesh + RT Core triangle intersection.

    Simulates the 3DGRT approach:
    1. BVH traversal with AABB node tests
    2. Leaf: test ray against 14-face bounding mesh (ray-triangle)
    3. If mesh hit: evaluate Gaussian density at hit point to confirm
    """

    name = "AABB-RTCore"

    def __init__(self, gaussians: List[Gaussian], bvh: BVHNode):
        self.gaussians = gaussians
        self.bvh = bvh

    def trace_ray(self, ray: Ray) -> Tuple[HitResult, SceneStats]:
        """Trace a single ray through the BVH, testing mesh intersections."""
        stats = SceneStats(total_rays=1)
        best_hit = HitResult()

        self._traverse(self.bvh, ray, best_hit, stats)
        return best_hit, stats

    def _traverse(self, node: BVHNode, ray: Ray, best_hit: HitResult, stats: SceneStats):
        # Node AABB test
        stats.total_aabb_tests += 1
        stats.total_flops += FLOP_RAY_AABB
        stats.total_bytes += BYTES_PER_BVH_NODE

        hit_aabb, t_near, t_far = ray_aabb_intersect(ray, node.aabb_min, node.aabb_max)
        if not hit_aabb:
            return

        if node.is_leaf:
            for gidx in node.leaf_indices:
                self._test_gaussian_mesh(gidx, ray, best_hit, stats)
        else:
            self._traverse(node.left, ray, best_hit, stats)
            self._traverse(node.right, ray, best_hit, stats)

    def _test_gaussian_mesh(self, gidx: int, ray: Ray, best_hit: HitResult, stats: SceneStats):
        g = self.gaussians[gidx]
        stats.total_gaussian_tests += 1

        # Gaussian AABB test (coarse)
        stats.total_aabb_tests += 1
        stats.total_flops += FLOP_RAY_AABB
        stats.total_bytes += 6 * FLOAT_SIZE  # load AABB
        hit_aabb, _, _ = ray_aabb_intersect(ray, g.aabb_min, g.aabb_max)
        if not hit_aabb:
            return

        # 14-triangle mesh test (fine)
        stats.total_bytes += BACKEND_A_BYTES_PER_GAUSSIAN
        mesh_hit = False
        triangles_tested = 0

        for tri in g.mesh_triangles:
            triangles_tested += 1
            stats.total_flops += FLOP_RAY_TRIANGLE
            hit_tri, t = ray_triangle_intersect(ray, tri[0], tri[1], tri[2])
            if hit_tri and t < best_hit.t if best_hit.hit else hit_tri:
                # Verify: check Gaussian density at hit point
                hit_point = ray.origin + t * ray.direction
                d = hit_point - g.center
                density_sq = d @ g.sigma_inv @ d
                stats.total_flops += FLOP_DENSITY_EVAL
                if density_sq <= TAU_SQ:
                    density = g.opacity * np.exp(-0.5 * density_sq)
                    if not best_hit.hit or t < best_hit.t:
                        best_hit.hit = True
                        best_hit.t = t
                        best_hit.density = density
                        best_hit.gaussian_index = gidx
                        best_hit.flops = stats.total_flops
                        best_hit.bytes_loaded = stats.total_bytes
                        mesh_hit = True
                else:
                    stats.total_false_positives += 1

        stats.total_triangles_tested += triangles_tested
        stats.total_flops += triangles_tested * FLOP_RAY_TRIANGLE
        if mesh_hit:
            stats.total_hits += 1


class GaussRTCoreBackend:
    """Backend B: Analytic ray-Gaussian intersection (hardware-native).

    Simulates a hypothetical RT Core with native Gaussian intersection:
    1. BVH traversal with AABB node tests (same BVH)
    2. Leaf: directly solve ray-Gaussian quadratic equation
    3. No triangle mesh, no false positives
    """

    name = "GaussRT-Core"

    def __init__(self, gaussians: List[Gaussian], bvh: BVHNode):
        self.gaussians = gaussians
        self.bvh = bvh

    def trace_ray(self, ray: Ray) -> Tuple[HitResult, SceneStats]:
        """Trace a single ray through the BVH, testing analytic Gaussian intersections."""
        stats = SceneStats(total_rays=1)
        best_hit = HitResult()
        self._traverse(self.bvh, ray, best_hit, stats)
        return best_hit, stats

    def _traverse(self, node: BVHNode, ray: Ray, best_hit: HitResult, stats: SceneStats):
        # Node AABB test (shared with Backend A)
        stats.total_aabb_tests += 1
        stats.total_flops += FLOP_RAY_AABB
        stats.total_bytes += BYTES_PER_BVH_NODE

        hit_aabb, t_near, t_far = ray_aabb_intersect(ray, node.aabb_min, node.aabb_max)
        if not hit_aabb:
            return

        if node.is_leaf:
            for gidx in node.leaf_indices:
                self._test_gaussian_analytic(gidx, ray, best_hit, stats)
        else:
            self._traverse(node.left, ray, best_hit, stats)
            self._traverse(node.right, ray, best_hit, stats)

    def _test_gaussian_analytic(self, gidx: int, ray: Ray, best_hit: HitResult, stats: SceneStats):
        g = self.gaussians[gidx]
        stats.total_gaussian_tests += 1

        # Gaussian AABB test (coarse, same as Backend A)
        stats.total_aabb_tests += 1
        stats.total_flops += FLOP_RAY_AABB
        stats.total_bytes += 6 * FLOAT_SIZE
        hit_aabb, _, _ = ray_aabb_intersect(ray, g.aabb_min, g.aabb_max)
        if not hit_aabb:
            return

        # Analytic ray-Gaussian intersection: solve quadratic
        # Load Gaussian params: center(3) + sigma_inv(6 sym) + opacity(1) = 10 floats
        stats.total_bytes += BACKEND_B_BYTES_PER_GAUSSIAN
        stats.total_flops += FLOP_RAY_GAUSSIAN_ANALYTIC

        # d = O - mu  (3 sub)
        d = ray.origin - g.center

        # a = D^T Sigma^{-1} D  (6 mul + 2 add)
        M = g.sigma_inv
        MD = M @ ray.direction        # 6 mul + 3 add (matrix-vector)
        a = np.dot(ray.direction, MD)  # 3 mul + 2 add

        # b = D^T Sigma^{-1} d  (reuse MD)
        b = np.dot(ray.direction, M @ d)  # 6 mul + 5 add (but reusing structure)

        # c = d^T Sigma^{-1} d  (6 mul + 2 add)
        Md = M @ d
        c = np.dot(d, Md)

        # discriminant: delta = b^2 - a*(c - tau^2)  (3 mul + 2 sub)
        delta = b * b - a * (c - TAU_SQ)

        if delta < 0 or a < 1e-12:
            return  # No intersection

        sqrt_delta = np.sqrt(delta)  # 1 sqrt
        t_near = (-b - sqrt_delta) / a  # 2 mul + 1 div
        t_far = (-b + sqrt_delta) / a   # 1 mul + 1 div (reuse sqrt_delta)

        if t_near < ray.t_min:
            t_near = t_far
        if t_near < ray.t_min or t_near > ray.t_max:
            return

        # Density evaluation at entry point
        stats.total_flops += FLOP_DENSITY_EVAL
        hit_point = ray.origin + t_near * ray.direction
        dd = hit_point - g.center
        density_sq = dd @ g.sigma_inv @ dd
        density = g.opacity * np.exp(-0.5 * density_sq)

        if density > 1e-6:
            if not best_hit.hit or t_near < best_hit.t:
                best_hit.hit = True
                best_hit.t = t_near
                best_hit.density = density
                best_hit.gaussian_index = gidx
                best_hit.flops = stats.total_flops
                best_hit.bytes_loaded = stats.total_bytes
            stats.total_hits += 1


class ReferenceBackend:
    """Reference backend: brute-force exact analytic intersection (ground truth).

    Tests every Gaussian for every ray. Used to verify correctness of BVH-based backends.
    """

    name = "Reference"

    def __init__(self, gaussians: List[Gaussian]):
        self.gaussians = gaussians

    def trace_ray(self, ray: Ray) -> Tuple[HitResult, SceneStats]:
        stats = SceneStats(total_rays=1)
        best_hit = HitResult()

        for gidx, g in enumerate(self.gaussians):
            stats.total_gaussian_tests += 1
            stats.total_flops += FLOP_RAY_GAUSSIAN_ANALYTIC + FLOP_DENSITY_EVAL
            stats.total_bytes += BACKEND_B_BYTES_PER_GAUSSIAN

            d = ray.origin - g.center
            M = g.sigma_inv
            a = ray.direction @ M @ ray.direction
            b = ray.direction @ M @ d
            c = d @ M @ d
            delta = b * b - a * (c - TAU_SQ)

            if delta < 0 or a < 1e-12:
                continue

            sqrt_delta = np.sqrt(delta)
            t_near = (-b - sqrt_delta) / a
            t_far = (-b + sqrt_delta) / a

            if t_near < ray.t_min:
                t_near = t_far
            if t_near < ray.t_min or t_near > ray.t_max:
                continue

            hit_point = ray.origin + t_near * ray.direction
            dd = hit_point - g.center
            density_sq = dd @ g.sigma_inv @ dd
            density = g.opacity * np.exp(-0.5 * density_sq)

            if density > 1e-6:
                stats.total_hits += 1
                if not best_hit.hit or t_near < best_hit.t:
                    best_hit.hit = True
                    best_hit.t = t_near
                    best_hit.density = density
                    best_hit.gaussian_index = gidx

        best_hit.flops = stats.total_flops
        best_hit.bytes_loaded = stats.total_bytes
        return best_hit, stats
