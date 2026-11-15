"""
Experiment 3: Replace the leaf AABB with an OBB — does the GaussRT-Core gain survive?
=====================================================================================
User question: "AABB 换成 OBB，是否还有这么大收益?"

Three ways to "switch to OBB" are measured on the FULL garden scene (439,929
Gaussians, first training view DSC07956 — same setup as exp2):

  A-14tri     exp2's Route A: 14-triangle bounding mesh on the RT Core
              triangle path (3DGRT-like).                      leaf 644+20 FLOPs
  A-OBB-tri   the Gaussian's tight OBB, triangulated into 12 triangles (6
              faces x 2), still on the existing RT Core path.  leaf 552+20 FLOPs
  A-OBB-ana   ray-OBB analytic test — a hypothetical custom-primitive
              intersection unit that natively tests boxes.       leaf  50+20 FLOPs
  B           analytic ray-Gaussian quadratic (GaussRT-Core).   leaf  41+20 FLOPs

Structural facts encoded in the model:
  * The 3-sigma ellipsoid is INSCRIBED in its OBB (half-extents = 3*sigma_i in
    the principal frame):  ellipsoid ⊆ OBB.
  * The OBB is NOT inscribed in the ellipsoid's tight AABB (box corners stick
    out):  AABB(ellipsoid) ⊊ AABB(OBB).  A ray can hit the OBB while missing
    the tight AABB — but such hits are always box-corner false positives (no
    ellipsoid underneath), so an OBB route may use the tight AABB as its
    coarse filter and lose nothing real. Both variants are measured:
    "tight"  = coarse filter is the ellipsoid's tight AABB (best case for the
               OBB route, since it culls box-corner candidates for free), and
    "loose"  = leaf bound is AABB(OBB), what a naive OBB system would ship.
  * ray-OBB and the ray-Gaussian quadratic cost the same order of FLOPs
    (~50 vs 41): both are "transform + solve", no triangle fan, no sqrt vs
    sqrt dominance either way (the slab has 3 divisions, the quadratic has a
    sqrt + division — RT cores already carry both).

FLOP constants follow exp1/exp2 accounting:
  FLOP_RAY_OBB = 50 = o_local 18 (3 sub + 9 mul + 6 add)
                       d_local 15 (9 mul + 6 add)
                       slab    17 (3 div + 6 sub + 6 mul + min/max/cmp)
  (range 47..53 depending on precomputation; conclusions insensitive)

Fairness:
  * Same shared BVH (built on tight ellipsoid AABBs), same rays, same camera.
  * Traversal is identical for all routes; only the leaf fine test differs.
  * The quadratic is evaluated on every loose coarse pass as ground truth, so
    hit classification is exact for all routes.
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

# ─── FLOP / bandwidth accounting constants (same style as exp1/exp2) ───
FLOP_RAY_AABB = 12
FLOP_RAY_TRIANGLE = 46
FLOP_DENSITY_EVAL = 20
FLOP_ANALYTIC = 41
FLOP_RAY_OBB = 50
TAU_SQ = 9.0
T_MAX = 1e30
MAX_LEAF = 4
STACK_CAP = 128

FLOAT_SIZE = 4
BYTES_NODE = 6 * FLOAT_SIZE + 8
BYTES_GAABB = 6 * FLOAT_SIZE
BYTES_A14_LEAF = (6 + 14 * 3 * 3 + 10) * FLOAT_SIZE   # 568
BYTES_B_LEAF = 10 * FLOAT_SIZE                         # 40
BYTES_OBB_LEAF = 16 * FLOAT_SIZE                       # center3+R9+h3+opacity1
TRIS_PER_OBB = 12                                      # 6 faces x 2


def obb_extents(R, h):
    """Per-axis half-extents of the AABB that contains the OBB: e_i = sum_j |R_ij| h_j."""
    return np.einsum('nij,nj->ni', np.abs(R), h)


def compute_derived_exact(centers, scales, quats):
    """Like exp2.compute_derived but with an EXACT inverse (no +1e-8 I).

    exp1/exp2 regularized: inv(Sigma + 1e-8 I). In garden, 45% of Gaussians have
    an axis with s^2 < 1e-8, where that term dominates and sigma_inv describes a
    materially different ellipsoid than the (R, 3s) box shape. For the OBB-vs-
    ellipsoid comparison both must describe the SAME shape, so:
      - clamp scales at 1e-9 (only degenerate flat Gaussians),
      - invert R diag(s^2) R^T exactly.
    """
    R = exp2.quat_to_R(quats)
    sc = np.maximum(scales, 1e-9)
    s2 = sc ** 2
    sigma = np.einsum('nik,nk,njk->nij', R, s2, R)
    sigma_inv = np.linalg.inv(sigma)
    diag = np.stack([sigma[:, 0, 0], sigma[:, 1, 1], sigma[:, 2, 2]], 1)
    extents = 3.0 * np.sqrt(np.maximum(diag, 0.0))
    gmin = centers - extents
    gmax = centers + extents
    return sigma_inv, extents, gmin, gmax, R, sc


def obb_test(O, D, c, R, h):
    """Vectorized ray-OBB test (ray in world frame, box in Gaussian frame).

    Returns (hit, entry_t, exit_t, slab_lo). FLOP cost accounted as 50 outside.
    """
    oc = O - c
    ol = np.einsum('pk,pkl->pl', oc, R)     # R^T (O - c)
    dl = np.einsum('pk,pkl->pl', D, R)      # R^T D
    with np.errstate(divide='ignore', invalid='ignore'):
        invl = 1.0 / dl
    invl[~np.isfinite(invl)] = np.inf
    t1 = (-h - ol) * invl
    t2 = (h - ol) * invl
    t1 = np.nan_to_num(t1, nan=np.inf, posinf=np.inf)
    t2 = np.nan_to_num(t2, nan=-np.inf, posinf=np.inf)
    lo = np.minimum(t1, t2).max(1)
    hi = np.maximum(t1, t2).min(1)
    hit = np.maximum(lo, 0.0) <= np.minimum(hi, T_MAX)
    entry = np.maximum(lo, 0.0)
    return hit, entry, hi, lo


def trace_all_obb(O, D, bvh, centers, sigma_inv, R, h, obb_ext, tight_ext):
    """Wavefront traversal (identical to exp2) with OBB fine-test accounting.

    Coarse filter uses the LOOSE AABB (AABB of the OBB) so every OBB hit is
    reachable; the tight-AABB sub-mask is computed alongside (accounting only)
    to also report the best-case "tight coarse" variant.
    The analytic quadratic is evaluated on every loose pass as ground truth.
    """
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
    hits_per_ray = np.zeros(Rn, np.int64)
    gauss_tests_pr = np.zeros(Rn, np.int64)
    loose_pass_pr = np.zeros(Rn, np.int64)
    tight_pass_pr = np.zeros(Rn, np.int64)
    obb_pass_pr = np.zeros(Rn, np.int64)
    obb_tight_pr = np.zeros(Rn, np.int64)
    t_err_chunks = []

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
        ri = ri[hit]
        node = node[hit]
        if len(ri) == 0:
            it += 1
            continue

        isleaf = left[node] < 0
        rii = ri[~isleaf]
        ndi = node[~isleaf]
        if len(rii):
            s = sp[rii]
            if int(s.max()) + 2 > STACK_CAP:
                raise RuntimeError('BVH stack overflow')
            stack[rii, s] = left[ndi]
            stack[rii, s + 1] = right[ndi]
            sp[rii] = s + 2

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

                # ── coarse: LOOSE AABB (AABB of the OBB) ──
                c = centers[gidx]
                e = obb_ext[gidx]
                ta = (c - e - O[rv]) * invD[rv]
                tb = (c + e - O[rv]) * invD[rv]
                ta = np.nan_to_num(ta, nan=np.inf, posinf=np.inf)
                tb = np.nan_to_num(tb, nan=-np.inf, posinf=np.inf)
                glo = np.minimum(ta, tb).max(1)
                ghi = np.maximum(ta, tb).min(1)
                loose_pass = np.maximum(glo, 0.0) <= np.minimum(ghi, T_MAX)
                nloose = int(loose_pass.sum())
                C['loose_pass'] += nloose
                np.add.at(loose_pass_pr, rv, loose_pass.astype(np.int64))
                if nloose == 0:
                    continue
                rlp = rv[loose_pass]
                glp = gidx[loose_pass]

                # ── tight-AABB sub-mask (accounting only, not a counted route) ──
                et = tight_ext[glp]
                ta2 = (centers[glp] - et - O[rlp]) * invD[rlp]
                tb2 = (centers[glp] + et - O[rlp]) * invD[rlp]
                ta2 = np.nan_to_num(ta2, nan=np.inf, posinf=np.inf)
                tb2 = np.nan_to_num(tb2, nan=-np.inf, posinf=np.inf)
                tlo2 = np.minimum(ta2, tb2).max(1)
                thi2 = np.maximum(ta2, tb2).min(1)
                tight_pass = np.maximum(tlo2, 0.0) <= np.minimum(thi2, T_MAX)
                C['tight_pass'] += int(tight_pass.sum())
                np.add.at(tight_pass_pr, rlp, tight_pass.astype(np.int64))

                # ── ground-truth analytic quadratic (same math as exp2) ──
                M = sigma_inv[glp]
                d = O[rlp] - centers[glp]
                Dv = D[rlp]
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
                C['analytic_hits'] += int(ell_hit.sum())
                C['b_density_evals'] += int(ell_hit.sum())
                np.add.at(hits_per_ray, rlp, ell_hit.astype(np.int64))

                # ── OBB fine test on every loose pass ──
                obb_hit, entry_obb, hi_obb, lo_obb = obb_test(
                    O[rlp], D[rlp], centers[glp], R[glp], h[glp])
                C['obb_tests'] += nloose
                C['obb_pass'] += int(obb_hit.sum())
                np.add.at(obb_pass_pr, rlp, obb_hit.astype(np.int64))
                obb_tight = obb_hit & tight_pass
                C['obb_pass_tight'] += int(obb_tight.sum())
                np.add.at(obb_tight_pr, rlp, obb_tight.astype(np.int64))
                # box-corner false positives of the tight variant
                C['obb_fp_tight'] += int((obb_tight & ~ell_hit).sum())

                # t-error: ellipsoid entry vs box entry, both entered from outside
                m = obb_tight & ell_hit & (tn >= 0) & (lo_obb >= 0)
                if m.any():
                    te = (entry[m] - entry_obb[m]) / np.maximum(np.abs(entry[m]), 1e-9)
                    t_err_chunks.append(te)

        it += 1
        if it % 5000 == 0:
            print(f'    [iter {it}] active={na} nodes={C["node_tests"]:,} '
                  f'gauss_tests={C["gauss_tests"]:,}', flush=True)

    t_err = (np.concatenate(t_err_chunks) if t_err_chunks
             else np.zeros(0, dtype=np.float64))
    per_ray = {
        'gauss_tests': gauss_tests_pr, 'loose_pass': loose_pass_pr,
        'tight_pass': tight_pass_pr, 'obb_pass': obb_pass_pr,
        'obb_tight': obb_tight_pr,
    }
    return C, node_visits, hits_per_ray, per_ray, t_err


# ─────────────────────────── self-test ───────────────────────────
def selftest():
    """Single rotated Gaussian + 3 probe rays; all expected values hand-derived."""
    ang = np.pi / 4                     # 45 deg about Z
    q = np.array([[np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)]])
    centers = np.array([[0.0, 0.0, 0.0]])
    scales = np.array([[0.1, 0.2, 0.3]])
    R = exp2.quat_to_R(q)
    h = 3.0 * scales
    sigma_inv, extents, gmin, gmax = exp2.compute_derived(centers, scales, q)
    oext = obb_extents(R, h)

    # tight AABB half-extents: 3*sqrt(diag(Sigma)); Sigma_xx = .5*.01+.5*.04 = .025
    exp_x = 3 * np.sqrt(0.025)
    assert abs(extents[0, 0] - exp_x) < 1e-9 and abs(extents[0, 1] - exp_x) < 1e-9
    assert abs(extents[0, 2] - 0.9) < 1e-9
    # loose (AABB of OBB) x/y: c*0.3 + s*0.6
    exp_o = 0.7071067811865476 * 0.9
    assert abs(oext[0, 0] - exp_o) < 1e-9 and abs(oext[0, 1] - exp_o) < 1e-9
    assert oext[0, 0] > extents[0, 0], 'OBB corners must stick out of tight AABB'

    # ray 1: through center along +X. Box entry t = 2 - 0.3/sqrt(0.5)
    O = np.array([[-2.0, 0.0, 0.0]])
    D = np.array([[1.0, 0.0, 0.0]])
    hit, entry, hi, lo = obb_test(O, D, centers, R, h)
    t_obb = 2.0 - 0.3 / np.sqrt(0.5)
    assert hit[0] and abs(entry[0] - t_obb) < 1e-9
    # ellipsoid entry: t = 2 - sqrt(9 / (0.5/0.01 + 0.5/0.04)) = 2 - sqrt(9/62.5)
    t_ell = 2.0 - np.sqrt(9.0 / 62.5)
    assert t_ell > t_obb, 'ellipsoid is inside the box: entry must be later'
    te_expected = (t_ell - t_obb) / t_ell

    # ray 2: (0.46, 0.46, -5) along +Z: passes the tight AABB (|0.46| < 0.4743)
    # but in the box frame lands at x' = 0.65 > h_x = 0.3 -> OBB miss
    O2 = np.array([0.46, 0.46, -5.0])
    D2 = np.array([0.0, 0.0, 1.0])
    hit2, _, _, _ = obb_test(O2[None], D2[None], centers, R, h)
    assert not hit2[0]

    # ray 3: R @ (0.25, 0.55, 0) = (-0.212, 0.566, 0): |y| = 0.566 > tight 0.4743
    # but < loose 0.6364.  With the BVH built on TIGHT boxes this ray is rejected
    # at the node and never reaches the leaf — and that is CORRECT for an OBB
    # route (this ray can only ever hit the box corner, never the ellipsoid).

    # tracer-level: 3 rays through a 1-Gaussian BVH
    bvh = exp2.build_flat_bvh(centers, gmin, gmax)
    p3 = R[0] @ np.array([0.25, 0.55, 0.0])
    Oa = np.stack([O[0], O2, np.array([p3[0], p3[1], -5.0])])
    Da = np.stack([D[0], D2, np.array([0.0, 0.0, 1.0])])
    C, nv, hpr, per, te = trace_all_obb(Oa, Da, bvh, centers, sigma_inv,
                                        R, h, oext, extents)
    assert C['gauss_tests'] == 2, C['gauss_tests']
    assert C['loose_pass'] == 2, C['loose_pass']
    assert C['tight_pass'] == 2, C['tight_pass']       # rays 1,2
    assert C['obb_pass'] == 1, C['obb_pass']           # ray 1 only
    assert C['obb_pass_tight'] == 1, C['obb_pass_tight']
    assert C['analytic_hits'] == 1
    assert hpr.tolist() == [1, 0, 0]
    assert len(te) == 1 and abs(te[0] - te_expected) < 1e-4, (te, te_expected)

    print('selftest OK:')
    print(f'  tight AABB x-extent {extents[0,0]:.4f} (expected {exp_x:.4f})')
    print(f'  loose AABB x-extent {oext[0,0]:.4f} (expected {exp_o:.4f})')
    print(f'  box entry {t_obb:.6f}, ellipsoid entry {t_ell:.6f}, '
          f'rel t-error {te_expected:.4%}')


# ─────────────────────────── summary ───────────────────────────
def summarize(C, per_ray, node_visits, hits, t_err, C2, per2, nv2, hits2, n):
    shared = (C['node_tests'] + C['gauss_tests']) * FLOP_RAY_AABB
    shared_bytes = C['node_tests'] * BYTES_NODE + C['gauss_tests'] * BYTES_GAABB

    # Route B (from exp2 tracer, tight coarse)
    b_leaf = C2['analytic_tests'] * FLOP_ANALYTIC + C2['b_density_evals'] * FLOP_DENSITY_EVAL
    b_total = shared + b_leaf
    # Route A: 14-triangle mesh (exp2)
    a14_leaf = C2['tri_tests_all14'] * FLOP_RAY_TRIANGLE + C2['a_density_evals'] * FLOP_DENSITY_EVAL
    a14_total = shared + a14_leaf
    # A-OBB triangulated (12 tri), tight coarse (best case)
    aot_leaf = C['tight_pass'] * (TRIS_PER_OBB * FLOP_RAY_TRIANGLE) + C['obb_pass_tight'] * FLOP_DENSITY_EVAL
    aot_total = shared + aot_leaf
    # A-OBB analytic, tight coarse (best case)
    aobt_leaf = C['tight_pass'] * FLOP_RAY_OBB + C['obb_pass_tight'] * FLOP_DENSITY_EVAL
    aobt_total = shared + aobt_leaf
    # A-OBB analytic, loose coarse (leaf bound = AABB(OBB))
    aobl_leaf = C['loose_pass'] * FLOP_RAY_OBB + C['obb_pass'] * FLOP_DENSITY_EVAL
    aobl_total = shared + aobl_leaf

    # per-ray gain distribution: A-OBB-analytic-tight vs B
    shared_pr = (node_visits + per_ray['gauss_tests']) * FLOP_RAY_AABB
    aobt_pr = shared_pr + per_ray['tight_pass'] * FLOP_RAY_OBB + per_ray['obb_tight'] * FLOP_DENSITY_EVAL
    shared_pr_b = (nv2 + per2['gauss_tests']) * FLOP_RAY_AABB
    b_pr = shared_pr_b + per2['aabb_pass'] * FLOP_ANALYTIC + hits2 * FLOP_DENSITY_EVAL
    gain_pr = aobt_pr / np.maximum(b_pr, 1)

    return {
        'per_ray_avg': {
            'node_tests': round(C['node_tests'] / n, 1),
            'gauss_tests': round(C['gauss_tests'] / n, 1),
            'loose_aabb_pass': round(C['loose_pass'] / n, 1),
            'tight_aabb_pass': round(C['tight_pass'] / n, 1),
            'obb_pass': round(C['obb_pass'] / n, 1),
            'obb_pass_tight': round(C['obb_pass_tight'] / n, 1),
            'analytic_hits': round(C['analytic_hits'] / n, 1),
        },
        'flops': {
            'shared_per_ray': round(shared / n, 1),
            'a14': {'leaf': round(a14_leaf / n, 1), 'total': round(a14_total / n, 1),
                    'gain_vs_b': round(a14_total / b_total, 2)},
            'a_obb_tri_tight': {'leaf': round(aot_leaf / n, 1), 'total': round(aot_total / n, 1),
                                'gain_vs_b': round(aot_total / b_total, 2)},
            'a_obb_ana_tight': {'leaf': round(aobt_leaf / n, 1), 'total': round(aobt_total / n, 1),
                                'gain_vs_b': round(aobt_total / b_total, 2)},
            'a_obb_ana_loose': {'leaf': round(aobl_leaf / n, 1), 'total': round(aobl_total / n, 1),
                                'gain_vs_b': round(aobl_total / b_total, 2)},
            'b': {'leaf': round(b_leaf / n, 1), 'total': round(b_total / n, 1)},
        },
        'per_ray_gain_aobt_vs_b': {
            'mean': round(float(gain_pr.mean()), 2),
            'p10': round(float(np.percentile(gain_pr, 10)), 2),
            'p50': round(float(np.median(gain_pr)), 2),
            'p90': round(float(np.percentile(gain_pr, 90)), 2),
        },
        'quality': {
            'obb_fp_rate_tight': round(C['obb_fp_tight'] / max(C['obb_pass_tight'], 1), 4),
            't_err_rel_mean': round(float(t_err.mean()), 4) if len(t_err) else None,
            't_err_rel_p50': round(float(np.median(t_err)), 4) if len(t_err) else None,
            't_err_rel_p90': round(float(np.percentile(t_err, 90)), 4) if len(t_err) else None,
            't_err_rel_max': round(float(t_err.max()), 4) if len(t_err) else None,
            't_err_samples': int(len(t_err)),
        },
        'bytes': {
            'a14': {'per_ray': round((shared_bytes + C2['gauss_aabb_pass'] * BYTES_A14_LEAF) / n, 1),
                    'gain_vs_b': round((shared_bytes + C2['gauss_aabb_pass'] * BYTES_A14_LEAF) /
                                       (shared_bytes + C2['gauss_aabb_pass'] * BYTES_B_LEAF), 2)},
            'a_obb': {'per_ray': round((shared_bytes + C['tight_pass'] * BYTES_OBB_LEAF) / n, 1),
                      'gain_vs_b': round((shared_bytes + C['tight_pass'] * BYTES_OBB_LEAF) /
                                         (shared_bytes + C2['gauss_aabb_pass'] * BYTES_B_LEAF), 2)},
            'b': {'per_ray': round((shared_bytes + C2['gauss_aabb_pass'] * BYTES_B_LEAF) / n, 1)},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene-dir', default=r'D:\AIProject\paper\gaussian-splatting-440k\output\garden-images2-30k-440k')
    ap.add_argument('--step', type=int, default=32)
    ap.add_argument('--camera-id', type=int, default=0)
    ap.add_argument('--max-gaussians', type=int, default=-1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    ply_path = os.path.join(args.scene_dir, 'point_cloud', 'iteration_30000', 'point_cloud.ply')
    cams = json.load(open(os.path.join(args.scene_dir, 'cameras.json')))
    cam = cams[args.camera_id]
    print(f"Camera: id={cam['id']} img={cam['img_name']} {cam['width']}x{cam['height']}")

    t0 = time.time()
    centers, scales, quats, opacity = exp2.load_ply_fast(ply_path, args.max_gaussians)
    sigma_inv, extents, gmin, gmax, R, sc = compute_derived_exact(centers, scales, quats)
    h = 3.0 * sc
    oext = obb_extents(R, h)
    print(f"Loaded {len(centers):,} Gaussians; derived in {time.time() - t0:.1f}s")
    print(f"OBB loose/tight AABB volume ratio (mean): "
          f"{float((oext.prod(1) / np.maximum(extents.prod(1), 1e-18)).mean()):.3f}")

    bvh = exp2.build_flat_bvh(centers, gmin, gmax)
    print(f"BVH: {bvh['num_nodes']:,} nodes, max depth {bvh['max_depth']}")

    O, D, grid = exp2.rays_from_camera(cam, args.step)
    n = len(O)
    print(f"Rays: {n} (grid {grid[0]}x{grid[1]}, step {args.step})")

    print("Running exp2 tracer (A-14tri mesh + Route B baseline)...")
    t0 = time.time()
    C2, nv2, hits2, per2 = exp2.trace_all(O, D, bvh, centers, sigma_inv, gmin, gmax, extents,
                                          progress_every=10000)
    print(f"  done in {time.time() - t0:.1f}s")

    print("Running OBB tracer...")
    t0 = time.time()
    C3, nv3, hits3, per3, t_err = trace_all_obb(O, D, bvh, centers, sigma_inv, R, h, oext, extents)
    print(f"  done in {time.time() - t0:.1f}s")

    # ── consistency checks (same traversal, same rays) ──
    checks = {
        'node_tests_match': C3['node_tests'] == C2['node_tests'],
        'gauss_tests_match': C3['gauss_tests'] == C2['gauss_tests'],
        'analytic_hits_match': C3['analytic_hits'] == C2['analytic_hits'],
        'tight_pass_matches_exp2_aabb_pass': C3['tight_pass'] == C2['gauss_aabb_pass'],
        'loose_ge_tight': C3['loose_pass'] >= C3['tight_pass'],
        't_err_nonnegative': bool(len(t_err) == 0 or t_err.min() >= -1e-9),
    }
    for k, v in checks.items():
        print(f"  check {k}: {'OK' if v else 'FAIL'}")
    assert all(checks.values()), 'consistency checks failed'

    res = summarize(C3, per3, nv3, hits3, t_err, C2, per2, nv2, hits2, n)
    res['scene'] = 'garden'
    res['num_gaussians'] = int(len(centers))
    res['num_rays'] = int(n)
    res['ray_grid_step'] = args.step
    res['camera'] = {'id': cam['id'], 'img_name': cam['img_name']}
    res['flop_constants'] = {
        'ray_aabb': FLOP_RAY_AABB, 'ray_triangle': FLOP_RAY_TRIANGLE,
        'density_eval': FLOP_DENSITY_EVAL, 'analytic_gaussian': FLOP_ANALYTIC,
        'ray_obb': FLOP_RAY_OBB, 'tris_per_obb': TRIS_PER_OBB,
    }
    res['hits_per_ray'] = {
        'mean': round(float(hits3.mean()), 2),
        'median': round(float(np.median(hits3)), 2),
        'max': int(hits3.max()),
    }

    out_path = args.out or os.path.join(os.path.dirname(_HERE), 'results', 'exp3_obb_bound.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    p = res['per_ray_avg']
    print('\n===== per-ray averages =====')
    for k, v in p.items():
        print(f"  {k:<20} {v:>10.1f}")
    fl = res['flops']
    print('\n===== FLOPs / gain (garden full scene, first training view) =====')
    print(f"{'route':<28} {'leaf F/ray':>12} {'total F/ray':>12} {'gain vs B':>10}")
    print(f"{'A: 14-tri mesh (exp2)':<28} {fl['a14']['leaf']:>12.0f} {fl['a14']['total']:>12.0f} {fl['a14']['gain_vs_b']:>9.2f}x")
    print(f"{'A: OBB triangulated (12tri)':<28} {fl['a_obb_tri_tight']['leaf']:>12.0f} {fl['a_obb_tri_tight']['total']:>12.0f} {fl['a_obb_tri_tight']['gain_vs_b']:>9.2f}x")
    print(f"{'A: OBB analytic (tight)':<28} {fl['a_obb_ana_tight']['leaf']:>12.0f} {fl['a_obb_ana_tight']['total']:>12.0f} {fl['a_obb_ana_tight']['gain_vs_b']:>9.2f}x")
    print(f"{'A: OBB analytic (loose)':<28} {fl['a_obb_ana_loose']['leaf']:>12.0f} {fl['a_obb_ana_loose']['total']:>12.0f} {fl['a_obb_ana_loose']['gain_vs_b']:>9.2f}x")
    print(f"{'B: analytic Gaussian':<28} {fl['b']['leaf']:>12.0f} {fl['b']['total']:>12.0f} {'1.00':>9}x")
    pg = res['per_ray_gain_aobt_vs_b']
    print(f"\nPer-ray gain A-OBB-ana(tight) vs B: mean {pg['mean']}x  "
          f"p10 {pg['p10']}x  p50 {pg['p50']}x  p90 {pg['p90']}x")
    q = res['quality']
    print(f"\nOBB box-corner FP rate (tight): {q['obb_fp_rate_tight']:.1%}")
    if q['t_err_rel_mean'] is not None:
        print(f"t-error (box entry vs ellipsoid entry, relative): "
              f"mean {q['t_err_rel_mean']:.2%}  p50 {q['t_err_rel_p50']:.2%}  "
              f"p90 {q['t_err_rel_p90']:.2%}  max {q['t_err_rel_max']:.2%}  "
              f"({q['t_err_samples']:,} samples)")
    bw = res['bytes']
    print(f"\nBytes/ray: A14={bw['a14']['per_ray']:.0f} (gain {bw['a14']['gain_vs_b']}x)  "
          f"A-OBB={bw['a_obb']['per_ray']:.0f} (gain {bw['a_obb']['gain_vs_b']}x)  "
          f"B={bw['b']['per_ray']:.0f}")
    print(f"\nResults saved: {out_path}")


if __name__ == '__main__':
    main()
