"""
Experiment 1: Instruction Gain Verification
=============================================
Core experiment that measures FLOP count, bandwidth, and cycle count
for both intersection backends across all available MipNeRF360 scenes.
"""

import sys
import os
import json
import time
import numpy as np

# Add sim directory to path
sim_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sim_dir)

from intersection_simulator import Gaussian, Ray, SceneStats, load_ply_gaussians
from bvh_builder import BVHBuilder
from backends.intersection_backends import (
    AABBRTCoreBackend, GaussRTCoreBackend,
    BACKEND_A_BYTES_PER_GAUSSIAN, BACKEND_B_BYTES_PER_GAUSSIAN
)


def generate_camera_rays(num_rays: int, image_width: int = 1600, image_height: int = 900,
                         fov_deg: float = 60.0) -> list:
    """Generate a grid of camera rays simulating a perspective camera."""
    rays = []
    fov_rad = np.radians(fov_deg)
    aspect = image_width / image_height
    tan_half_fov = np.tan(fov_rad / 2)

    # Camera at origin looking down -Z
    origin = np.array([0.0, 0.0, 5.0])

    # Subsample rays
    step_w = max(1, image_width // int(np.sqrt(num_rays)))
    step_h = max(1, image_height // int(np.sqrt(num_rays)))

    count = 0
    for py in range(step_h // 2, image_height, step_h):
        for px in range(step_w // 2, image_width, step_w):
            ndc_x = (2.0 * (px + 0.5) / image_width - 1.0) * aspect * tan_half_fov
            ndc_y = (1.0 - 2.0 * (py + 0.5) / image_height) * tan_half_fov
            direction = np.array([ndc_x, ndc_y, -1.0])
            direction = direction / np.linalg.norm(direction)
            rays.append(Ray(origin=origin.copy(), direction=direction))
            count += 1
            if count >= num_rays:
                return rays
    return rays


def run_experiment(ply_path: str, scene_name: str, num_rays: int = 2000,
                   max_gaussians: int = 50000) -> dict:
    """Run the instruction gain experiment for a single scene."""
    print(f"\n{'='*60}")
    print(f"Scene: {scene_name}")
    print(f"Loading PLY: {ply_path} (max {max_gaussians} Gaussians)...")

    t0 = time.time()
    gaussians = load_ply_gaussians(ply_path, max_gaussians=max_gaussians)
    t_load = time.time() - t0
    print(f"  Loaded {len(gaussians)} Gaussians in {t_load:.2f}s")

    # Build shared BVH
    print(f"  Building BVH...")
    t0 = time.time()
    bvh_builder = BVHBuilder(max_leaf_size=4)
    bvh = bvh_builder.build(gaussians)
    t_bvh = time.time() - t0
    num_nodes = bvh_builder.count_nodes(bvh)
    max_depth = bvh_builder.max_depth(bvh)
    print(f"  BVH built in {t_bvh:.2f}s: {num_nodes} nodes, max depth {max_depth}")

    # Generate camera rays
    print(f"  Generating {num_rays} camera rays...")
    rays = generate_camera_rays(num_rays)

    # Run Backend A: AABB-RTCore
    print(f"  Running Backend A (AABB-RTCore)...")
    backend_a = AABBRTCoreBackend(gaussians, bvh)
    t0 = time.time()
    stats_a = SceneStats()
    hits_a = 0
    for ray in rays:
        hit, s = backend_a.trace_ray(ray)
        stats_a.total_flops += s.total_flops
        stats_a.total_bytes += s.total_bytes
        stats_a.total_hits += s.total_hits
        stats_a.total_false_positives += s.total_false_positives
        stats_a.total_triangles_tested += s.total_triangles_tested
        stats_a.total_aabb_tests += s.total_aabb_tests
        stats_a.total_gaussian_tests += s.total_gaussian_tests
        if hit.hit:
            hits_a += 1
    t_a = time.time() - t0
    stats_a.total_rays = len(rays)
    print(f"    Done in {t_a:.2f}s. Hits: {hits_a}/{len(rays)}")

    # Run Backend B: GaussRT-Core
    print(f"  Running Backend B (GaussRT-Core)...")
    backend_b = GaussRTCoreBackend(gaussians, bvh)
    t0 = time.time()
    stats_b = SceneStats()
    hits_b = 0
    for ray in rays:
        hit, s = backend_b.trace_ray(ray)
        stats_b.total_flops += s.total_flops
        stats_b.total_bytes += s.total_bytes
        stats_b.total_hits += s.total_hits
        stats_b.total_false_positives += s.total_false_positives
        stats_b.total_triangles_tested += s.total_triangles_tested
        stats_b.total_aabb_tests += s.total_aabb_tests
        stats_b.total_gaussian_tests += s.total_gaussian_tests
        if hit.hit:
            hits_b += 1
    t_b = time.time() - t0
    stats_b.total_rays = len(rays)
    print(f"    Done in {t_b:.2f}s. Hits: {hits_b}/{len(rays)}")

    # Compute results
    flop_gain = stats_a.total_flops / max(stats_b.total_flops, 1)
    bandwidth_gain = stats_a.total_bytes / max(stats_b.total_bytes, 1)
    fp_rate_a = stats_a.total_false_positives / max(stats_a.total_gaussian_tests, 1)
    fp_rate_b = stats_b.total_false_positives / max(stats_b.total_gaussian_tests, 1)
    avg_k_a = stats_a.total_triangles_tested / max(len(rays), 1) / 14  # avg Gaussians tested per ray
    avg_k_b = stats_b.total_gaussian_tests / max(len(rays), 1)

    result = {
        "scene": scene_name,
        "num_gaussians": len(gaussians),
        "num_rays": len(rays),
        "bvh_nodes": num_nodes,
        "bvh_max_depth": max_depth,
        "bvh_build_time_s": round(t_bvh, 3),
        "load_time_s": round(t_load, 3),
        "backend_a": {
            "name": "AABB-RTCore",
            "total_flops": stats_a.total_flops,
            "avg_flops_per_ray": round(stats_a.avg_flops_per_ray, 1),
            "total_bytes": stats_a.total_bytes,
            "avg_bytes_per_ray": round(stats_a.avg_bytes_per_ray, 1),
            "total_hits": stats_a.total_hits,
            "total_false_positives": stats_a.total_false_positives,
            "false_positive_rate": round(fp_rate_a, 4),
            "total_triangles_tested": stats_a.total_triangles_tested,
            "avg_gaussians_tested_per_ray": round(avg_k_a, 2),
            "wall_time_s": round(t_a, 3),
        },
        "backend_b": {
            "name": "GaussRT-Core",
            "total_flops": stats_b.total_flops,
            "avg_flops_per_ray": round(stats_b.avg_flops_per_ray, 1),
            "total_bytes": stats_b.total_bytes,
            "avg_bytes_per_ray": round(stats_b.avg_bytes_per_ray, 1),
            "total_hits": stats_b.total_hits,
            "total_false_positives": stats_b.total_false_positives,
            "false_positive_rate": round(fp_rate_b, 4),
            "avg_gaussians_tested_per_ray": round(avg_k_b, 2),
            "wall_time_s": round(t_b, 3),
        },
        "gain": {
            "flop_reduction": round(flop_gain, 2),
            "bandwidth_reduction": round(bandwidth_gain, 2),
            "false_positive_eliminated": stats_a.total_false_positives,
        }
    }

    print(f"\n  Results for {scene_name}:")
    print(f"    FLOP gain:       {flop_gain:.2f}x  (A={stats_a.avg_flops_per_ray:.0f} B={stats_b.avg_flops_per_ray:.0f} FLOPs/ray)")
    print(f"    Bandwidth gain:  {bandwidth_gain:.2f}x  (A={stats_a.avg_bytes_per_ray:.0f} B={stats_b.avg_bytes_per_ray:.0f} B/ray)")
    print(f"    False positive:  A={fp_rate_a:.2%}  B={fp_rate_b:.2%}")

    return result


def main():
    """Run experiment across all available scenes."""
    output_base = r"D:\AIProject\paper\gaussian-splatting-440k\output"
    results_dir = os.path.join(sim_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    scenes = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
    all_results = []

    for scene in scenes:
        ply_path = os.path.join(output_base, f"{scene}-images2-30k-440k", "point_cloud", "iteration_30000", "point_cloud.ply")
        if not os.path.exists(ply_path):
            print(f"WARNING: PLY not found for {scene}: {ply_path}")
            continue

        # Use limited Gaussians for Python prototype speed
        result = run_experiment(ply_path, scene, num_rays=500, max_gaussians=10000)
        all_results.append(result)

    # Save aggregated results
    results_path = os.path.join(results_dir, "exp1_instruction_gain.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n\nResults saved to {results_path}")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"{'SUMMARY: Instruction Gain Across Scenes':^80}")
    print(f"{'='*80}")
    print(f"{'Scene':<12} {'Gaussians':>10} {'FLOP A':>10} {'FLOP B':>10} {'Gain':>8} {'BW Gain':>8} {'FP A':>8}")
    print(f"{'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8}")
    for r in all_results:
        print(f"{r['scene']:<12} {r['num_gaussians']:>10} "
              f"{r['backend_a']['avg_flops_per_ray']:>10.0f} "
              f"{r['backend_b']['avg_flops_per_ray']:>10.0f} "
              f"{r['gain']['flop_reduction']:>7.2f}x "
              f"{r['gain']['bandwidth_reduction']:>7.2f}x "
              f"{r['backend_a']['false_positive_rate']:>7.2%}")

    # Compute geometric mean
    if all_results:
        geo_flop = np.exp(np.mean([np.log(r['gain']['flop_reduction']) for r in all_results]))
        geo_bw = np.exp(np.mean([np.log(r['gain']['bandwidth_reduction']) for r in all_results]))
        print(f"\n  Geometric Mean FLOP Gain:   {geo_flop:.2f}x")
        print(f"  Geometric Mean BW Gain:      {geo_bw:.2f}x")


if __name__ == "__main__":
    main()
