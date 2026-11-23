"""
Experiment 6: Route A becomes a world-axis-aligned bounding CUBE (closed,
12 triangles), and per-ray primitive-hit statistics are reported.

User request:
  (1) Replace Route A's broken "14-triangle" octahedron+cube hybrid with a
      proper closed cube, rebuild Route A and re-run.
  (2) Add per-ray statistics of how many primitives each ray hits (not just
      the mean over all rays).

Design (per user: cube = world-axis-aligned, half-extent = 3*sqrt(diag(Sigma))):
  - The cube IS the tight AABB, modeled as a CLOSED box: 6 faces x 2 triangles
    = 12 triangles (vs the broken 14-triangle hybrid before).
  - Because the cube is world-axis-aligned, ray-cube intersection is exactly the
    3-axis slab test. We still count it as 12 ray-triangle tests (Moller-Trumbore,
    46 FLOP each) to keep the FLOP accounting directly comparable with exp2's
    Route A (which charged 14 x 46). This isolates "mesh shape" as the only change.
  - CUBE_HIT == the tight AABB slab pass. There are NO false negatives (closed
    box, no gaps).

per-ray primitive-hit stats added:
  ell_hits_pr   — how many gaussians a ray truly hits (analytic ellipsoid)
  cube_hits_pr  — how many cubes (tight AABB) a ray hits
  obb_hits_pr   — how many OBBs a ray hits (tight trigger)
  tri_tests_pr  — Route A triangle tests (12 x cube hits)
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import exp2_full_garden_first_view as exp2
import exp3_obb_bound as e3

# ─── FLOP constants (same as exp2/exp3) ───
FLOP_RAY_AABB = 12
FLOP_RAY_TRIANGLE = 46
FLOP_DENSITY_EVAL = 20
FLOP_ANALYTIC = 41
FLOP_RAY_OBB = 50
TAU_SQ = 9.0
T_MAX = 1e30
MAX_LEAF = 4
STACK_CAP = 128

# Route A cube: 6 faces x 2 triangles = 12 triangles
TRIS_PER_CUBE = 12


def trace_cube(O, D, bvh, centers, sigma_inv, R, h, tight_ext):
    """Wavefront traversal identical to exp2/exp3, with:
      - Route A fine test = CLOSED world-axis cube (== tight AABB slab),
        charged as 12 ray-triangle tests, hits = cube_hits.
      - Route OBB fine test on the tight-AABB trigger (unified).
      - Route B ellipsoid analytic (ground truth).
    Returns per-ray primitive-hit counts for all three."""
    node_min = bvh['node_min']; node_max = bvh['node_max']
    left = bvh['left']; right = bvh['right']
    leaf_start = bvh['leaf_start']; leaf_cnt = bvh['leaf_cnt']
    order = bvh['order']

    Rn = len(O)
    with np.errstate(divide='ignore', invalid='ignore'):
        invD = 1.0 / D
    invD[~np.isfinite(invD)] = np.inf

    stack = np.zeros((Rn, STACK_CAP), np.int32)
    sp = np.ones(Rn, np.int32)
    stack[:, 0] = 0

    C = defaultdict(int)
    node_visits = np.zeros(Rn, np.int64)
    ell_hits_pr = np.zeros(Rn, np.int64)
    cube_hits_pr = np.zeros(Rn, np.int64)
    obb_hits_pr = np.zeros(Rn, np.int64)
    tri_tests_pr = np.zeros(Rn, np.int64)
    tight_pass_pr = np.zeros(Rn, np.int64)

    it = 0
    while True:
        alive = sp > 0
        na = int(alive.sum())
        if na == 0:
            break
        ri = np.nonzero(alive)[0]
        node = stack[ri, sp[ri] - 1].copy()
        sp[ri] -= 1
        C['node_tests'] += na
        node_visits[ri] += 1

        t1 = (node_min[node] - O[ri]) * invD[ri]
        t2 = (node_max[node] - O[ri]) * invD[ri]
        t1 = np.nan_to_num(t1, nan=np.inf, posinf=np.inf)
        t2 = np.nan_to_num(t2, nan=-np.inf, posinf=np.inf)
        tlo = np.minimum(t1, t2).max(1)
        thi = np.maximum(t1, t2).min(1)
        hit = np.maximum(tlo, 0.0) <= np.minimum(thi, T_MAX)
        ri = ri[hit]; node = node[hit]
        if len(ri) == 0:
            it += 1
            continue

        isleaf = left[node] < 0
        rii = ri[~isleaf]; ndi = node[~isleaf]
        if len(rii):
            s = sp[rii]
            stack[rii, s] = left[ndi]
            stack[rii, s + 1] = right[ndi]
            sp[rii] = s + 2

        ril = ri[isleaf]; ndl = node[isleaf]
        if len(ril):
            for j in range(MAX_LEAF):
                valid = j < leaf_cnt[ndl]
                if not valid.any():
                    continue
                rv = ril[valid]; nv = ndl[valid]
                gidx = order[leaf_start[nv] + j]
                C['gauss_tests'] += len(rv)

                # gaussian tight-AABB (== cube) coarse test
                c = centers[gidx]
                e = tight_ext[gidx]
                ta = (c - e - O[rv]) * invD[rv]
                tb = (c + e - O[rv]) * invD[rv]
                ta = np.nan_to_num(ta, nan=np.inf, posinf=np.inf)
                tb = np.nan_to_num(tb, nan=-np.inf, posinf=np.inf)
                glo = np.minimum(ta, tb).max(1)
                ghi = np.maximum(ta, tb).min(1)
                cube_pass = np.maximum(glo, 0.0) <= np.minimum(ghi, T_MAX)
                npass = int(cube_pass.sum())
                C['tight_pass'] += npass
                np.add.at(tight_pass_pr, rv, cube_pass.astype(np.int64))
                C['cube_hits'] += npass
                np.add.at(cube_hits_pr, rv, cube_pass.astype(np.int64))
                C['tri_tests'] += npass * TRIS_PER_CUBE
                np.add.at(tri_tests_pr, rv, cube_pass.astype(np.int64) * TRIS_PER_CUBE)
                if npass == 0:
                    continue
                rp = rv[cube_pass]; gp = gidx[cube_pass]

                # analytic ellipsoid (ground truth)
                M = sigma_inv[gp]
                d = O[rp] - centers[gp]
                Dv = D[rp]
                Dm = np.einsum('pk,pkl->pl', Dv, M)
                dm = np.einsum('pk,pkl->pl', d, M)
                qa = np.einsum('pl,pl->p', Dm, Dv)
                qb = np.einsum('pl,pl->p', Dm, d)
                qc = np.einsum('pl,pl->p', dm, d)
                delta = qb * qb - qa * (qc - TAU_SQ)
                okq = (delta >= 0) & (qa > 1e-12)
                qsafe = np.where(qa > 1e-12, qa, 1.0)
                sq = np.sqrt(np.where(delta >= 0, delta, 0.0))
                tn = (-qb - sq) / qsafe
                tf = (-qb + sq) / qsafe
                entry = np.where(tn >= 0.0, tn, tf)
                ell_hit = okq & (tf >= 0.0) & (entry >= 0.0) & (entry <= T_MAX)
                C['ell_hits'] += int(ell_hit.sum())
                np.add.at(ell_hits_pr, rp, ell_hit.astype(np.int64))

                # OBB fine test on tight trigger
                obb_hit, _, _, _ = e3.obb_test(O[rp], D[rp], centers[gp], R[gp], h[gp])
                C['obb_hits'] += int(obb_hit.sum())
                np.add.at(obb_hits_pr, rp, obb_hit.astype(np.int64))

        it += 1
        if it % 5000 == 0:
            print(f'    [iter {it}] active={na} nodes={C["node_tests"]:,} '
                  f'gauss_tests={C["gauss_tests"]:,}', flush=True)

    return C, {
        'ell_hits': ell_hits_pr, 'cube_hits': cube_hits_pr,
        'obb_hits': obb_hits_pr, 'tri_tests': tri_tests_pr,
        'tight_pass': tight_pass_pr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene-dir', default=r'D:\AIProject\paper\gaussian-splatting-440k\output\garden-images2-30k-440k')
    ap.add_argument('--step', type=int, default=32)
    ap.add_argument('--camera-id', type=int, default=0)
    ap.add_argument('--max-gaussians', type=int, default=-1)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ply_path = os.path.join(args.scene_dir, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
    cams = json.load(open(os.path.join(args.scene_dir, 'cameras.json')))
    cam = cams[args.camera_id]
    print(f"Camera: id={cam['id']} img={cam['img_name']}")

    t0 = time.time()
    centers, scales, quats, opacity = exp2.load_ply_fast(ply_path, args.max_gaussians)
    sigma_inv, extents, gmin, gmax, R, sc = e3.compute_derived_exact(centers, scales, quats)
    h = 3.0 * sc
    print(f"Loaded {len(centers):,} gaussians in {time.time()-t0:.1f}s")
    print(f"cube half-extent == tight AABB = 3*sqrt(diag(Sigma)); closed, 12 triangles")

    bvh = exp2.build_flat_bvh(centers, gmin, gmax)
    print(f"BVH: {bvh['num_nodes']:,} nodes, max depth {bvh['max_depth']}")

    O, D, grid = exp2.rays_from_camera(cam, args.step)
    n = len(O)
    print(f"Rays: {n}")

    t0 = time.time()
    C, per = trace_cube(O, D, bvh, centers, sigma_inv, R, h, extents)
    print(f"Traversal in {time.time()-t0:.1f}s")

    n = len(O)
    res = {
        'scene': 'garden',
        'num_gaussians': int(len(centers)),
        'num_rays': int(n),
        'ray_grid_step': args.step,
        'camera': {'id': cam['id'], 'img_name': cam['img_name']},
        'cube': {'closed': True, 'triangles': TRIS_PER_CUBE,
                  'half_extent': '3*sqrt(diag(Sigma)) == tight AABB', 'axis': 'world-aligned'},
        'per_ray_avg': {
            'node_tests': round(C['node_tests']/n, 1),
            'gauss_tests': round(C['gauss_tests']/n, 1),
            'tight_pass_cube_hits': round(C['tight_pass']/n, 1),
            'tri_tests_routeA': round(C['tri_tests']/n, 1),
            'cube_hits': round(C['cube_hits']/n, 1),
            'obb_hits': round(C['obb_hits']/n, 1),
            'ellipsoid_hits': round(C['ell_hits']/n, 1),
        },
        'per_ray_primitive_hits': {
            'ellipsoid': {
                'mean': round(float(per['ell_hits'].mean()), 2),
                'median': round(float(np.median(per['ell_hits'])), 1),
                'p10': round(float(np.percentile(per['ell_hits'], 10)), 1),
                'p90': round(float(np.percentile(per['ell_hits'], 90)), 1),
                'max': int(per['ell_hits'].max()),
                'zero': int((per['ell_hits']==0).sum()),
            },
            'cube': {
                'mean': round(float(per['cube_hits'].mean()), 2),
                'median': round(float(np.median(per['cube_hits'])), 1),
                'p10': round(float(np.percentile(per['cube_hits'], 10)), 1),
                'p90': round(float(np.percentile(per['cube_hits'], 90)), 1),
                'max': int(per['cube_hits'].max()),
                'zero': int((per['cube_hits']==0).sum()),
            },
            'obb': {
                'mean': round(float(per['obb_hits'].mean()), 2),
                'median': round(float(np.median(per['obb_hits'])), 1),
                'p10': round(float(np.percentile(per['obb_hits'], 10)), 1),
                'p90': round(float(np.percentile(per['obb_hits'], 90)), 1),
                'max': int(per['obb_hits'].max()),
                'zero': int((per['obb_hits']==0).sum()),
            },
        },
        'quality': {
            'cube_false_positive_rate': round(
                max(C['cube_hits'] - C['ell_hits'], 0) / max(C['cube_hits'], 1), 4),
            'cube_false_negative_rate': round(
                max(C['ell_hits'] - C['cube_hits'], 0) / max(C['ell_hits'], 1), 6),
        },
    }

    shared = (C['node_tests'] + C['gauss_tests']) * FLOP_RAY_AABB
    a_cube_leaf = C['tri_tests'] * FLOP_RAY_TRIANGLE + C['cube_hits'] * FLOP_DENSITY_EVAL
    b_leaf = C['tight_pass'] * FLOP_ANALYTIC + C['ell_hits'] * FLOP_DENSITY_EVAL
    obb_leaf = C['tight_pass'] * FLOP_RAY_OBB + C['obb_hits'] * FLOP_DENSITY_EVAL
    res['flops'] = {
        'shared_per_ray': round(shared/n, 1),
        'route_a_cube_leaf': round(a_cube_leaf/n, 1),
        'route_a_cube_total': round((shared + a_cube_leaf)/n, 1),
        'route_obb_leaf': round(obb_leaf/n, 1),
        'route_obb_total': round((shared + obb_leaf)/n, 1),
        'route_b_ellipsoid_leaf': round(b_leaf/n, 1),
        'route_b_ellipsoid_total': round((shared + b_leaf)/n, 1),
        'gain_cube_vs_ellipsoid': round((shared + a_cube_leaf) / (shared + b_leaf), 2),
        'gain_obb_vs_ellipsoid': round((shared + obb_leaf) / (shared + b_leaf), 2),
    }

    out_path = args.out or os.path.join(os.path.dirname(_HERE), 'results', 'exp6_cube_routeA.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print('\n===== per-ray averages =====')
    for k, v in res['per_ray_avg'].items():
        print(f'  {k:<22} {v:>8.1f}')
    print('\n===== per-ray primitive-hit counts =====')
    for name, s in res['per_ray_primitive_hits'].items():
        print(f'  {name:<10} mean {s["mean"]:>6.2f}  median {s["median"]:>6.1f}  '
              f'p10 {s["p10"]:>6.1f}  p90 {s["p90"]:>6.1f}  max {s["max"]:>5d}  zero {s["zero"]:>6d}')
    print('\n===== FLOPs / gain =====')
    fl = res['flops']
    print(f'  shared traversal: {fl["shared_per_ray"]:.0f}/ray')
    print(f'  Route A (cube)    leaf {fl["route_a_cube_leaf"]:.0f}  total {fl["route_a_cube_total"]:.0f}  gain {fl["gain_cube_vs_ellipsoid"]}x')
    print(f'  Route OBB         leaf {fl["route_obb_leaf"]:.0f}  total {fl["route_obb_total"]:.0f}  gain {fl["gain_obb_vs_ellipsoid"]}x')
    print(f'  Route B (ellip)   leaf {fl["route_b_ellipsoid_leaf"]:.0f}  total {fl["route_b_ellipsoid_total"]:.0f}')
    print(f'\nQuality: cube FP {res["quality"]["cube_false_positive_rate"]:.1%}, FN {res["quality"]["cube_false_negative_rate"]:.4%}')
    print(f'Results saved: {out_path}')


if __name__ == '__main__':
    main()
