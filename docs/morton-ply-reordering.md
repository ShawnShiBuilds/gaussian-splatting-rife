# Offline Morton reordering for 3DGS PLY files

## Goal

`tools/reorder_ply_morton.py` is an offline post-training utility that rewrites a
3D Gaussian Splatting PLY so Gaussians that are close in world space are also
close in the file. The intended use is to improve data locality during model
loading, initialization, and rendering: nearby rows are more likely to share
pages/cache lines when the renderer later touches all attributes of a Gaussian.

## Algorithm

1. Read the PLY with `plyfile`.
2. Read each vertex's `x`, `y`, and `z` as world-space position.
3. Compute the scene axis-aligned bounding box.
4. Normalize each axis independently to `[0, 1]`.
5. Quantize each axis to `2**bits - 1` levels (default: 21 bits/axis).
6. Interleave the x/y/z bits into a 63-bit Morton (Z-order) code:

   ```text
   code bit 3*j+0 = x bit j
   code bit 3*j+1 = y bit j
   code bit 3*j+2 = z bit j
   ```

7. Stable-sort vertices by code. Equal codes retain the source order.
8. Reorder the complete structured vertex array, then atomically write the PLY.

All properties are moved together. Therefore `x/y/z`, scales, rotations,
opacity, DC color, and spherical-harmonic coefficients remain attached to the
same Gaussian. ASCII/binary format, byte order, header comments, `obj_info`,
property names, property types, and non-vertex elements are preserved.

## Usage

Create a new file (recommended):

```powershell
python tools/reorder_ply_morton.py point_cloud/point_cloud.ply `
  --output point_cloud/point_cloud_morton.ply
```

Replace the original and keep a backup:

```powershell
python tools/reorder_ply_morton.py point_cloud/point_cloud.ply `
  --in-place --backup point_cloud/point_cloud_original.ply
```

Useful options:

- `--bits N`: quantization bits per axis, 1-21. The default 21 uses 63 code
  bits and avoids signed 64-bit overflow.
- `--report report.json`: save point count, bounding box, timing, and output
  paths as JSON.
- `--overwrite`: replace an existing destination or backup.
- `--quiet`: suppress the console summary.

A larger `--bits` value makes the curve finer but less robust to very small
position noise. A smaller value produces larger spatial clusters before final
stable sorting. For most trained 3DGS files, the default 21-bit setting is a
good starting point.

## Cache-locality design rationale

A 3DGS vertex row contains many scalar attributes used together by the
rasterizer. The file's row order is therefore the natural grouping unit. A
Morton curve maps 3D proximity to 1D order better than component-wise sorting:
at each prefix, points stay inside progressively smaller axis-aligned cubes.
Stable sorting by the resulting code groups Gaussians from the same small
spatial cube into contiguous rows. If the renderer reads rows sequentially or
uploads them to buffers in file order, adjacent Gaussians are more likely to
be in the same memory page or cache line.

This is an offline locality optimization, not a replacement for the runtime
depth/tile sort in the rasterizer. Runtime rendering still performs its normal
per-view rasterization and sorting. The benefit depends on scene distribution,
file layout, allocator behavior, and renderer access pattern; measure it with
the target viewer or renderer before and after conversion.

## Correctness and safety

- Non-finite x/y/z values are rejected.
- The output is written to a temporary file in the destination directory and
  replaced atomically, so a failed write does not leave a partial output.
- `--in-place` copies the original to `--backup` before replacement when a
  backup path is supplied.
- The utility does not alter Gaussian parameters; it only changes row order.
- The output remains a standard 3DGS PLY and can be rendered with existing
  viewers and loading code.

## Verification

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The tests cover bit spreading, Morton order stability, PLY property
preservation, and round-trip data equality.

## Limitations

- The tool currently loads one full PLY in memory, then makes one reordered
  structured-array copy. This is simple and reliable for typical trained 3DGS
  models; very large models should be run on a machine with enough RAM.
- Morton order is scene-bbox dependent. Reordering models separately means
  their internal locality is optimized, but there is no shared global curve.
- Cache-hit improvement is empirical. Use renderer-level measurements such as
  page-cache hit rate, load time, or frame time before/after conversion.
