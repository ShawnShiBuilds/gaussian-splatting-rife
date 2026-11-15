"""
Experiment 2: Full-scene ray tracing on garden with the FIRST training camera view
==================================================================================
User request:
  (1) Test the FULL garden scene (~440K Gaussians) with ray tracing, using the
      first training camera view (cameras.json id 0, DSC07956).
  (2) Quantify how much of the claimed gain survives once you account for the
      fact that -- apart from leaf primitives -- the whole BVH traversal is
      shared AABB work in BOTH routes.

Design decisions vs exp1:
  - FLOP accounting bug fixed: exp1's Backend A double-counted the 14-triangle
    mesh FLOPs (once per-triangle inside the loop, then again as a batch),
    inflating Route A's cost ~2x. This experiment counts each triangle test once.
  - One shared traversal computes BOTH backends' counters on the identical set
    of (ray, node) and (ray, Gaussian) pairs -> guaranteed fair comparison.
  - Wavefront traversal: all rays advance through the same flat BVH together
    (structurally identical to a GPU wavefront BVH walker), fully vectorized
    in numpy, so the full 439,929-Gaussian scene is tractable in Python.
  - Secondary metric: triangle tests counted "with any-hit early exit"
    (stop at first hit face) in addition to the all-14-faces count.
  - False positives are classified against ground truth: a mesh hit is a
    false positive iff the ray does NOT intersect the 3-sigma ellipsoid
    (the analytic quadratic has no valid root). Misses (ellipsoid hit but no
    mesh hit) are also reported -- these are an artifact of the simulator's
    crude octahedron+cube hybrid mesh, which is not a true circumscribed
    bounding mesh; real 3DGRT polytopes do not miss.

FLOP / byte constants are identical to exp1 so numbers stay comparable.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

SIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─── FLOP / bandwidth accounting constants (identical to exp1) ───
FLOP_RAY_AABB = 12          # slab test per node / per Gaussian AABB
FLOP_RAY_TRIANGLE = 46      # Moller-Trumbore per triangle
FLOP_DENSITY_EVAL = 20      # alpha * exp(-0.5 x^T Sigma^-1 x)
FLOP_ANALYTIC = 41          # analytic ray-Gaussian quadratic
TAU = 3.0
TAU_SQ = TAU * TAU
T_MAX = 1e30
MAX_LEAF = 4

FLOAT_SIZE = 4
BYTES_NODE = 6 * FLOAT_SIZE + 2 * 4               # AABB(6f) + 2 child ptrs
BYTES_GAABB = 6 * FLOAT_SIZE                      # Gaussian AABB load
BYTES_A_LEAF = (6 + 14 * 3 * 3 + 10) * FLOAT_SIZE  # AABB+14tri+density params
BYTES_B_LEAF = 10 * FLOAT_SIZE                    # center+sigma_inv+opacity

# ─── 14-face bounding mesh (exact replica of exp1's _build_14face_mesh) ───
# 14 vertices: 6 octahedron axis points (ids 0-5) + 8 cube corners (ids 6-13),
# expressed as sign patterns multiplied by the per-axis 3-sigma extents.
VERT_SIGNS = np.array([
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],  # oct
    [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],                        # cube +
    [1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1],                    # cube -
], dtype=np.float64)
# triangles[:14] of the original builder: 8 octahedron faces + first 6 cube faces
TRI = np.array([
    [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
    [0, 5, 2], [2, 5, 1], [1, 5, 3], [3, 5, 0],
    [6, 7, 8], [6, 8, 9], [10, 12, 11], [10, 13, 12], [6, 9, 13], [6, 13, 10],
], dtype=np.int64)
TRI_A = TRI[:, 0]
TRI_B = TRI[:, 1]
TRI_C = TRI[:, 2]


# ─── Fast PLY loading (np.frombuffer; exp1's struct.unpack is too slow at 440K) ───
def load_ply_fast(path, max_gaussians=-1):
    with open(path, 'rb') as f:
        header_lines = []
        while True:
            line = f.readline()
            header_lines.append(line)
            if line.startswith(b'end_header'):
                break
        num_vertices = 0
        props = []
        for line in header_lines:
            if line.startswith(b'element vertex'):
                num_vertices = int(line.split()[2])
            elif line.startswith(b'property'):
                parts = line.split()
                props.append((parts[1].decode(), parts[2].decode()))
        if max_gaussians > 0:
            num_vertices = min(num_vertices, max_gaussians)
        type_map = {'float': '<f4', 'double': '<f8', 'uchar': 'u1',
                    'int': '<i4', 'uint': '<u4'}
        dtype = np.dtype([(name, type_map[ptype]) for ptype, name in props])
        raw = f.read(num_vertices * dtype.itemsize)
        data = np.frombuffer(raw, dtype=dtype, count=num_vertices)

    centers = np.stack([data['x'], data['y'], data['z']], 1).astype(np.float64)
    scales = np.exp(np.stack(
        [data['scale_0'], data['scale_1'], data['scale_2']], 1).astype(np.float64))
    quats = np.stack(
        [data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3']], 1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-data['opacity'].astype(np.float64)))
    return centers, scales, quats, opacity


def quat_to_R(quats):
    """Quaternion (w,x,y,z) -> rotation matrices (N,3,3). Same formula as exp1."""
    q = quats / (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def compute_derived(centers, scales, quats):
    """Vectorized equivalent of Gaussian.compute_derived()."""
    R = quat_to_R(quats)                                   # (N,3,3)
    s2 = scales ** 2
    sigma = np.einsum('nik,nk,njk->nij', R, s2, R)          # R diag(s^2) R^T
    sigma_inv = np.linalg.inv(sigma + 1e-8 * np.eye(3))
    # diag of each (N,3,3) covariance
    diag = np.stack([sigma[:, 0, 0], sigma[:, 1, 1], sigma[:, 2, 2]], 1)
    extents = TAU * np.sqrt(np.maximum(diag, 1e-12))   # 3-sigma AABB half-extents
    gmin = centers - extents
    gmax = centers + extents
    return sigma_inv, extents, gmin, gmax


# ─── Flat median-split BVH (shared by both backends; LBVH-style, fully vectorized) ───
def build_flat_bvh(centers, gmin, gmax, max_leaf=MAX_LEAF):
    from collections import deque
    N = len(centers)
    order = np.arange(N, dtype=np.int64)

    node_min_l, node_max_l = [], []
    node_left_l, node_right_l = [], []
    node_start_l, node_cnt_l = [], []

    def new_node(s, e):
        i = order[s:e]
        node_min_l.append(gmin[i].min(0))
        node_max_l.append(gmax[i].max(0))
        node_left_l.append(-1)
        node_right_l.append(-1)
        node_start_l.append(s)
        node_cnt_l.append(e - s)
        return len(node_min_l) - 1

    root = new_node(0, N)
    pending = deque([(0, N, root, 0)])
    max_depth = 0
    while pending:
        s, e, nid, depth = pending.popleft()
        if depth > max_depth:
            max_depth = depth
        cnt = e - s
        if cnt <= max_leaf:
            continue
        i = order[s:e]
        cen = centers[i]
        cmin = cen.min(0)
        cmax = cen.max(0)
        axis = int(np.argmax(cmax - cmin))
        mid = cnt // 2
        # partition in-place around the median centroid along the chosen axis
        part = np.argpartition(cen[:, axis], mid)
        order[s:e] = i[part]
        lc = new_node(s, s + mid)
        rc = new_node(s + mid, e)
        node_left_l[nid] = lc
        node_right_l[nid] = rc
        pending.append((s, s + mid, lc, depth + 1))
        pending.append((s + mid, e, rc, depth + 1))

    bvh = {
        'node_min': np.array(node_min_l),
        'node_max': np.array(node_max_l),
        'left': np.array(node_left_l, dtype=np.int64),
        'right': np.array(node_right_l, dtype=np.int64),
        'leaf_start': np.array(node_start_l, dtype=np.int64),
        'leaf_cnt': np.array(node_cnt_l, dtype=np.int64),
        'order': order,
        'num_nodes': len(node_min_l),
        'max_depth': max_depth,
        'num_leaves': sum(1 for c in node_cnt_l if c > 0 and node_left_l[node_cnt_l.index(c)] == -1) if False else sum(
            1 for l, c in zip(node_left_l, node_cnt_l) if l == -1),
    }
    return bvh


# ─── Camera ray generation from cameras.json entry ───
def rays_from_camera(cam, step):
    """
    cameras.json convention (derived from scene/__init__.py camera_to_JSON +
    utils/graphics_utils.py getWorld2View2):
      stored 'rotation' Rj = (view rotation)^-1 = camera-to-world rotation,
      stored 'position'   = camera center in world.
    Pixel (u,v) -> camera-frame dir [(u-cx)/fx, (v-cy)/fy, 1] -> world via Rj @ d.
    """
    W, H, fx, fy = cam['width'], cam['height'], cam['fx'], cam['fy']
    Rj = np.array(cam['rotation'], dtype=np.float64)
    C = np.array(cam['position'], dtype=np.float64)
    cx, cy = W / 2.0, H / 2.0
    us = np.arange(step // 2, W, step, dtype=np.float64)
    vs = np.arange(step // 2, H, step, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    dc = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1).reshape(-1, 3)
    dw = dc @ Rj.T          # rows become Rj @ d_cam
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    origins = np.tile(C, (len(dw), 1))
    return origins, dw, (len(vs), len(us))


# ─── Wavefront tracer: one shared traversal, both backends' counters ───
def trace_all(O, D, bvh, centers, sigma_inv, gmin, gmax, extents,
              progress_every=5000):
    node_min = bvh['node_min']; node_max = bvh['node_max']
    left = bvh['left']; right = bvh['right']
    leaf_start = bvh['leaf_start']; leaf_cnt = bvh['leaf_cnt']
    order = bvh['order']

    Rn = len(O)
    with np.errstate(divide='ignore', invalid='ignore'):
        invD = 1.0 / D
    invD[~np.isfinite(invD)] = np.inf

    STACK_CAP = 128
    stack = np.zeros((Rn, STACK_CAP), np.int32)
    sp = np.ones(Rn, np.int32)
    stack[:, 0] = 0

    C = defaultdict(int)
    node_visits = np.zeros(Rn, np.int64)      # per-ray node AABB tests
    hits_per_ray = np.zeros(Rn, np.int64)     # per-ray analytic (ground-truth) hits
    gauss_tests_pr = np.zeros(Rn, np.int64)   # per-ray gaussian AABB tests
    aabb_pass_pr = np.zeros(Rn, np.int64)     # per-ray gaussian AABB passes
    tri_all14_pr = np.zeros(Rn, np.int64)     # per-ray 14-face tests (route A)
    tri_early_pr = np.zeros(Rn, np.int64)     # per-ray any-hit early-exit tests
    mesh_hits_pr = np.zeros(Rn, np.int64)     # per-ray mesh hits (route A)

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

        # slab test, vectorized over active rays
        t1 = (node_min[node] - O[ri]) * invD[ri]
        t2 = (node_max[node] - O[ri]) * invD[ri]
        t1 = np.nan_to_num(t1, nan=np.inf, posinf=np.inf)
        t2 = np.nan_to_num(t2, nan=-np.inf, posinf=np.inf)
        tlo = np.minimum(t1, t2).max(1)
        thi = np.maximum(t1, t2).min(1)
        hit = np.maximum(tlo, 0.0) <= np.minimum(thi, T_MAX)
        ri = ri[hit]
        node = node[hit]
        if len(ri) == 0:
            it += 1
            continue

        isleaf = left[node] < 0
        # internal nodes: push both children (DFS order like exp1's recursion)
        rii = ri[~isleaf]
        ndi = node[~isleaf]
        if len(rii):
            s = sp[rii]
            if int(s.max()) + 2 > STACK_CAP:
                raise RuntimeError('BVH stack overflow')
            stack[rii, s] = left[ndi]
            stack[rii, s + 1] = right[ndi]
            sp[rii] = s + 2

        # leaf nodes: test up to MAX_LEAF Gaussians, slot by slot (vectorized)
        ril = ri[isleaf]
        ndl = node[isleaf]
        if len(ril):
            for j in range(MAX_LEAF):
                valid = j < leaf_cnt[ndl]
                if not valid.any():
                    continue
                rv = ril[valid]
                nv = ndl[valid]
                gidx = order[leaf_start[nv] + j]
                C['gauss_tests'] += len(rv)
                np.add.at(gauss_tests_pr, rv, 1)

                # per-Gaussian AABB coarse test (shared by both backends)
                c = centers[gidx]
                e = extents[gidx]
                ta = (c - e - O[rv]) * invD[rv]
                tb = (c + e - O[rv]) * invD[rv]
                ta = np.nan_to_num(ta, nan=np.inf, posinf=np.inf)
                tb = np.nan_to_num(tb, nan=-np.inf, posinf=np.inf)
                glo = np.minimum(ta, tb).max(1)
                ghi = np.maximum(ta, tb).min(1)
                pass_ = np.maximum(glo, 0.0) <= np.minimum(ghi, T_MAX)
                npass = int(pass_.sum())
                C['gauss_aabb_pass'] += npass
                np.add.at(aabb_pass_pr, rv, pass_.astype(np.int64))
                if npass == 0:
                    continue
                rp = rv[pass_]
                gp = gidx[pass_]

                # ── analytic quadratic: Backend B's fine test AND ground truth ──
                M = sigma_inv[gp]
                d = O[rp] - c[pass_]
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

                C['analytic_tests'] += npass
                C['analytic_hits'] += int(ell_hit.sum())
                C['b_density_evals'] += int(ell_hit.sum())
                np.add.at(hits_per_ray, rp, ell_hit.astype(np.int64))

                # ── 14-triangle mesh test: Backend A's fine test ──
                P = npass
                C['tri_tests_all14'] += 14 * P
                np.add.at(tri_all14_pr, rp, 14)
                V = c[pass_][:, None, :] + VERT_SIGNS[None, :, :] * e[pass_][:, None, :]
                T0 = V[:, TRI_A, :]
                T1 = V[:, TRI_B, :]
                T2 = V[:, TRI_C, :]
                E1 = T1 - T0
                E2 = T2 - T0
                Ov = O[rp][:, None, :]
                Dvv = D[rp][:, None, :]
                Hv = np.cross(Dvv, E2)
                aa = np.einsum('pjk,pjk->pj', E1, Hv)
                aok = np.abs(aa) > 1e-12
                asafe = np.where(aok, aa, 1.0)
                f = 1.0 / asafe
                Sv = Ov - T0
                u = np.einsum('pjk,pjk->pj', Sv, Hv) * f
                Qv = np.cross(Sv, E1)
                v = np.einsum('pjk,pjk->pj', Dvv, Qv) * f
                t = np.einsum('pjk,pjk->pj', E2, Qv) * f
                tri_hit = aok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-10) & (t < T_MAX)
                anyh = tri_hit.any(1)
                first = np.where(anyh, np.argmax(tri_hit, 1) + 1, 14)
                C['tri_tests_early'] += int(first.sum())
                np.add.at(tri_early_pr, rp, first)
                C['mesh_hits'] += int(anyh.sum())
                np.add.at(mesh_hits_pr, rp, anyh.astype(np.int64))

                # classification (stats only, NOT counted in A's FLOPs):
                #   false positive = mesh hit but ray misses the 3-sigma ellipsoid
                #   miss           = ellipsoid hit but mesh not hit (sim mesh artifact)
                C['false_positives'] += int((anyh & ~ell_hit).sum())
                C['misses'] += int((ell_hit & ~anyh).sum())
                if anyh.any():
                    C['a_density_evals'] += int(anyh.sum())

        it += 1
        if progress_every and it % progress_every == 0:
            print(f'    [iter {it}] active={na} nodes={C["node_tests"]:,} '
                  f'gauss_tests={C["gauss_tests"]:,}', flush=True)

    return C, node_visits, hits_per_ray, {
        'gauss_tests': gauss_tests_pr, 'aabb_pass': aabb_pass_pr,
        'tri_all14': tri_all14_pr, 'tri_early': tri_early_pr,
        'mesh_hits': mesh_hits_pr,
    }


def summarize(C, num_rays):
    n = num_rays
    per = {k: C[k] / n for k in C}

    shared_flops = (C['node_tests'] * FLOP_RAY_AABB + C['gauss_tests'] * FLOP_RAY_AABB)
    # Route A: all-14-faces triangle tests + density verify per mesh hit
    a_leaf = C['tri_tests_all14'] * FLOP_RAY_TRIANGLE + C['a_density_evals'] * FLOP_DENSITY_EVAL
    # Route A variant: any-hit early exit
    a_leaf_early = C['tri_tests_early'] * FLOP_RAY_TRIANGLE + C['a_density_evals'] * FLOP_DENSITY_EVAL
    # Route B: analytic quadratic per AABB-pass + density per hit
    b_leaf = C['analytic_tests'] * FLOP_ANALYTIC + C['b_density_evals'] * FLOP_DENSITY_EVAL

    a_flops = shared_flops + a_leaf
    a_flops_early = shared_flops + a_leaf_early
    b_flops = shared_flops + b_leaf

    a_bytes = (C['node_tests'] * BYTES_NODE + C['gauss_tests'] * BYTES_GAABB +
               C['gauss_aabb_pass'] * BYTES_A_LEAF)
    b_bytes = (C['node_tests'] * BYTES_NODE + C['gauss_tests'] * BYTES_GAABB +
               C['gauss_aabb_pass'] * BYTES_B_LEAF)

    return {
        'per_ray_avg': {k: round(v, 2) for k, v in per.items()},
        'flops': {
            'shared_traversal_per_ray': round(shared_flops / n, 1),
            'route_a_leaf_per_ray': round(a_leaf / n, 1),
            'route_a_leaf_early_per_ray': round(a_leaf_early / n, 1),
            'route_b_leaf_per_ray': round(b_leaf / n, 1),
            'route_a_total_per_ray': round(a_flops / n, 1),
            'route_a_total_early_per_ray': round(a_flops_early / n, 1),
            'route_b_total_per_ray': round(b_flops / n, 1),
            'gain_total': round(a_flops / b_flops, 2),
            'gain_total_earlyexit': round(a_flops_early / b_flops, 2),
            'gain_leaf_only': round(a_leaf / b_leaf, 2),
            'shared_fraction_of_route_b': round(shared_flops / b_flops, 3),
        },
        'bytes': {
            'route_a_per_ray': round(a_bytes / n, 1),
            'route_b_per_ray': round(b_bytes / n, 1),
            'bandwidth_gain': round(a_bytes / b_bytes, 2),
        },
        'quality': {
            'false_positive_rate_of_mesh_hits': round(
                C['false_positives'] / max(C['mesh_hits'], 1), 4),
            'miss_rate_of_true_hits': round(
                C['misses'] / max(C['analytic_hits'], 1), 4),
        },
    }


def write_png_gray(path, arr):
    """Minimal grayscale PNG writer (stdlib only)."""
    import struct
    import zlib
    h, w = arr.shape
    raw = b''.join(b'\x00' + arr[i].tobytes() for i in range(h))

    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 6))
    png += chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene-dir', default=r'D:\AIProject\paper\gaussian-splatting-440k\output\garden-images2-30k-440k')
    ap.add_argument('--step', type=int, default=64, help='pixel grid step (rays = (W/step)*(H/step))')
    ap.add_argument('--max-gaussians', type=int, default=-1)
    ap.add_argument('--camera-id', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ply_path = os.path.join(args.scene_dir, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
    cams_path = os.path.join(args.scene_dir, 'cameras.json')

    with open(cams_path, 'r') as f:
        cams = json.load(f)
    cam = cams[args.camera_id]
    print(f"Camera: id={cam['id']} img={cam['img_name']} {cam['width']}x{cam['height']} "
          f"fx={cam['fx']:.1f} fy={cam['fy']:.1f}")
    print(f"Position: {np.round(cam['position'], 3).tolist()}")

    t0 = time.time()
    centers, scales, quats, opacity = load_ply_fast(ply_path, args.max_gaussians)
    print(f"Loaded {len(centers):,} Gaussians in {time.time() - t0:.1f}s")
    sigma_inv, extents, gmin, gmax = compute_derived(centers, scales, quats)
    print(f"Derived sigma_inv/AABB in {time.time() - t0:.1f}s; "
          f"scene bbox min={np.round(gmin.min(0), 2)} max={np.round(gmax.max(0), 2)}")

    t0 = time.time()
    bvh = build_flat_bvh(centers, gmin, gmax)
    print(f"BVH: {bvh['num_nodes']:,} nodes, {bvh['num_leaves']:,} leaves, "
          f"max depth {bvh['max_depth']}, built in {time.time() - t0:.1f}s")

    O, D, grid = rays_from_camera(cam, args.step)
    print(f"Rays: {len(O)} (grid {grid[0]}x{grid[1]}, step {args.step})")

    t0 = time.time()
    C, node_visits, hits_per_ray, per_ray = trace_all(
        O, D, bvh, centers, sigma_inv, gmin, gmax, extents)
    t_trace = time.time() - t0
    print(f"Traversal finished in {t_trace:.1f}s "
          f"({len(O) / t_trace:.0f} rays/s in Python)")

    res = summarize(C, len(O))
    res['scene'] = 'garden'
    res['num_gaussians'] = int(len(centers))
    res['num_rays'] = int(len(O))
    res['ray_grid_step'] = args.step
    res['camera'] = {'id': cam['id'], 'img_name': cam['img_name'],
                     'width': cam['width'], 'height': cam['height']}
    res['bvh'] = {'num_nodes': int(bvh['num_nodes']),
                  'num_leaves': int(bvh['num_leaves']),
                  'max_depth': int(bvh['max_depth']), 'max_leaf_size': MAX_LEAF}
    res['node_visits_per_ray'] = {
        'mean': round(float(node_visits.mean()), 1),
        'median': round(float(np.median(node_visits)), 1),
        'max': int(node_visits.max()),
    }
    res['hits_per_ray'] = {
        'mean': round(float(hits_per_ray.mean()), 2),
        'median': round(float(np.median(hits_per_ray)), 2),
        'max': int(hits_per_ray.max()),
        'zero_hit_rays': int((hits_per_ray == 0).sum()),
    }

    # ─── Per-ray gain decomposition: how much survives the shared-BVH cost? ───
    shared_pr = (node_visits + per_ray['gauss_tests']) * FLOP_RAY_AABB
    a_leaf_pr = per_ray['tri_all14'] * FLOP_RAY_TRIANGLE + per_ray['mesh_hits'] * FLOP_DENSITY_EVAL
    a_early_pr = per_ray['tri_early'] * FLOP_RAY_TRIANGLE + per_ray['mesh_hits'] * FLOP_DENSITY_EVAL
    b_leaf_pr = per_ray['aabb_pass'] * FLOP_ANALYTIC + hits_per_ray * FLOP_DENSITY_EVAL
    a_total_pr = shared_pr + a_leaf_pr
    a_early_total_pr = shared_pr + a_early_pr
    b_total_pr = shared_pr + b_leaf_pr

    res['per_ray_gain'] = {
        'gain_total': {
            'mean': round(float(np.mean(a_total_pr / np.maximum(b_total_pr, 1))), 2),
            'p50': round(float(np.median(a_total_pr / np.maximum(b_total_pr, 1))), 2),
            'p10': round(float(np.percentile(a_total_pr / np.maximum(b_total_pr, 1), 10)), 2),
            'p90': round(float(np.percentile(a_total_pr / np.maximum(b_total_pr, 1), 90)), 2),
        },
        'gain_total_earlyexit': {
            'mean': round(float(np.mean(a_early_total_pr / np.maximum(b_total_pr, 1))), 2),
            'p50': round(float(np.median(a_early_total_pr / np.maximum(b_total_pr, 1))), 2),
            'p10': round(float(np.percentile(a_early_total_pr / np.maximum(b_total_pr, 1), 10)), 2),
            'p90': round(float(np.percentile(a_early_total_pr / np.maximum(b_total_pr, 1), 90)), 2),
        },
        'shared_frac_of_b_median': round(
            float(np.median(shared_pr / np.maximum(b_total_pr, 1))), 3),
    }

    # Stratify gain by per-ray hit count K (ground-truth hits)
    bins = np.array([0, 1, 5, 10, 20, 50, 100, 200, 10**9])
    labels = ['0', '1-4', '5-9', '10-19', '20-49', '50-99', '100-199', '200+']
    which = np.digitize(hits_per_ray, bins) - 1
    strat = []
    for li, lab in enumerate(labels):
        m = which == li
        if m.sum() < 10:
            continue
        strat.append({
            'hits_bin': lab,
            'n_rays': int(m.sum()),
            'mean_hits': round(float(hits_per_ray[m].mean()), 1),
            'shared_frac_of_B': round(float(np.mean(shared_pr[m] / np.maximum(b_total_pr[m], 1))), 3),
            'gain_total': round(float(np.mean(a_total_pr[m] / np.maximum(b_total_pr[m], 1))), 2),
            'gain_total_earlyexit': round(float(np.mean(a_early_total_pr[m] / np.maximum(b_total_pr[m], 1))), 2),
            'gain_leaf_only': round(float(np.mean(a_leaf_pr[m] / np.maximum(b_leaf_pr[m], 1))), 2),
        })
    res['gain_by_hit_count'] = strat
    res['trace_time_s'] = round(t_trace, 1)

    out_path = args.out or os.path.join(SIM_DIR, 'results', 'exp2_full_garden_first_view.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # hit-count map for visual sanity check against the training photo
    hit_img = hits_per_ray.reshape(grid).astype(np.float64)
    hi = hit_img.max() if hit_img.max() > 0 else 1
    png = ((hit_img / hi) * 255).clip(0, 255).astype(np.uint8)
    png_path = out_path.replace('.json', '_hitmap.png')
    write_png_gray(png_path, png)
    print(f"Hit map saved: {png_path}")

    print('\n===== SUMMARY (per ray) =====')
    p = res['per_ray_avg']
    print(f"node AABB tests:        {p['node_tests']:>10.1f}   (shared)")
    print(f"gaussian AABB tests:    {p['gauss_tests']:>10.1f}   (shared)")
    print(f"gaussian AABB passes:   {p['gauss_aabb_pass']:>10.1f}")
    print(f"tri tests (all 14):     {p['tri_tests_all14']:>10.1f}")
    print(f"tri tests (early exit): {p['tri_tests_early']:>10.1f}")
    print(f"mesh hits:              {p['mesh_hits']:>10.1f}")
    print(f"analytic hits:          {p['analytic_hits']:>10.1f}")
    print(f"false positives:        {p['false_positives']:>10.1f}   "
          f"({res['quality']['false_positive_rate_of_mesh_hits']:.1%} of mesh hits)")
    print(f"misses (mesh artifact): {p['misses']:>10.1f}   "
          f"({res['quality']['miss_rate_of_true_hits']:.1%} of true hits)")
    fl = res['flops']
    print(f"\nFLOPs/ray  shared traversal: {fl['shared_traversal_per_ray']:>10.1f}")
    print(f"FLOPs/ray  Route A leaf:     {fl['route_a_leaf_per_ray']:>10.1f} "
          f"(early-exit {fl['route_a_leaf_early_per_ray']:.1f})")
    print(f"FLOPs/ray  Route B leaf:     {fl['route_b_leaf_per_ray']:>10.1f}")
    print(f"FLOPs/ray  Route A total:    {fl['route_a_total_per_ray']:>10.1f} "
          f"(early-exit {fl['route_a_total_early_per_ray']:.1f})")
    print(f"FLOPs/ray  Route B total:    {fl['route_b_total_per_ray']:>10.1f}")
    print(f"GAIN total: {fl['gain_total']}x  (early-exit variant: {fl['gain_total_earlyexit']}x; "
          f"leaf-only: {fl['gain_leaf_only']}x)")
    print(f"shared fraction of Route B cost: {fl['shared_fraction_of_route_b']:.1%}")

    pg = res['per_ray_gain']
    print(f"\nPer-ray gain (ray-level, not aggregate):")
    print(f"  total:        mean {pg['gain_total']['mean']}x  "
          f"p50 {pg['gain_total']['p50']}x  p10 {pg['gain_total']['p10']}x  p90 {pg['gain_total']['p90']}x")
    print(f"  early-exit:   mean {pg['gain_total_earlyexit']['mean']}x  "
          f"p50 {pg['gain_total_earlyexit']['p50']}x  p10 {pg['gain_total_earlyexit']['p10']}x  p90 {pg['gain_total_earlyexit']['p90']}x")
    print(f"  shared fraction of B (median ray): {pg['shared_frac_of_b_median']:.1%}")

    print(f"\nGain stratified by per-ray hit count K (ground truth):")
    print(f"{'K bin':>8} {'rays':>6} {'meanK':>6} {'shared%B':>9} {'gain':>7} {'gain*':>7} {'leaf':>7}")
    for s in res['gain_by_hit_count']:
        print(f"{s['hits_bin']:>8} {s['n_rays']:>6} {s['mean_hits']:>6.1f} "
              f"{s['shared_frac_of_B']:>8.1%} {s['gain_total']:>6.2f}x "
              f"{s['gain_total_earlyexit']:>6.2f}x {s['gain_leaf_only']:>6.2f}x")

    bw = res['bytes']
    print(f"\nBytes/ray  A={bw['route_a_per_ray']:.0f}  B={bw['route_b_per_ray']:.0f}  "
          f"gain={bw['bandwidth_gain']}x")
    print(f"\nResults saved: {out_path}")


if __name__ == '__main__':
    main()
