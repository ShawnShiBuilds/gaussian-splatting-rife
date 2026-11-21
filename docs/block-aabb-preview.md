# Morton-block AABB rendering preview

`render_block_preview.py` renders a trained 3D Gaussian Splatting view and overlays
the world-space axis-aligned bounding boxes (AABBs) of contiguous Morton blocks.
It is a visualization and layout-design tool; it does not change the actual
rasterization order or replace per-tile depth sorting.

## What it renders

For a selected model and camera, the utility:

1. Loads the trained Gaussians.
2. Quantizes each Gaussian center on a 3D Morton (Z-order) curve.
3. Stable-sorts the Gaussians by Morton code.
4. Splits the sorted storage into fixed-size, memory-contiguous blocks.
5. Computes each block's conservative world-space AABB.
6. Projects each AABB's eight corners to the selected camera.
7. Draws the 12 box edges with a repeating 12-color palette.

The AABB is not just a bounding box of Gaussian centers. Each center is expanded
by the requested sigma-level support of its oriented ellipsoid. With the default
`--aabb_sigma 3`, the box conservatively contains the 3-sigma extent used by the
normal 3DGS rasterizer.

The base render is saved as `render.png`, the overlaid preview as
`block_preview.png`, and block metadata as `blocks.json`.

## Basic usage

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe render_block_preview.py `
  --model_path output\bicycle_images_30k_view0_every100_20260824 `
  --block_size 1024 `
  --camera_set train `
  --camera_index 0 `
  --output_path output\bicycle_block_preview_1024
```

The output directory is created automatically. When `--output_path` is omitted,
files are written beneath `<model_path>/block_preview/block_<block_size>/`.

## Comparing block sizes

Run the same view with several block sizes:

```powershell
foreach ($size in 128, 256, 512, 1024, 2048) {
  D:\AIProject\envs\gaussian_splatting\python.exe render_block_preview.py `
    --model_path output\bicycle_images_30k_view0_every100_20260824 `
    --camera_index 0 `
    --block_size $size `
    --output_path output\bicycle_block_preview_$size
}
```

Small blocks usually produce tighter boxes and better culling granularity, but
also more metadata and more box edges in the preview. Large blocks preserve
longer sequential scans but are more likely to overlap the camera frustum and
be selected during block-level culling.

## Useful options

- `--camera_set train|test`: choose the camera list.
- `--camera_index N`: zero-based camera index in that list.
- `--block_size N`: Gaussians per contiguous Morton block.
- `--morton_bits N`: quantization bits per axis (default 21).
- `--aabb_sigma N`: ellipsoid support used to expand each block AABB.
- `--block_indices "0,3-5"`: draw only selected blocks; default draws all.
- `--line_width N`: wireframe line width in pixels.
- `--line_alpha A`: wireframe opacity in `[0, 1]`.
- `--iteration N`: load a specific checkpoint; `-1` loads the newest one.
- `--quiet`: suppress progress output.

## Metadata

`blocks.json` records the model/camera, Morton settings, number of blocks,
selected/drawn counts, and every selected block's sorted row range:

```json
{
  "block_index": 12,
  "begin": 12288,
  "end": 13312,
  "count": 1024,
  "aabb_min": [-1.2, -3.4, 0.1],
  "aabb_max": [0.4, -2.1, 1.7]
}
```

The metadata also includes `block_palette` and each block's repeating `color_rgb`,
so the preview can be reproduced or audited externally.

The row range refers to the stable Morton-sorted order computed by this preview.
It is not an index into the original PLY row order unless the PLY was already
reordered with `tools/reorder_ply_morton.py`.

A block is omitted from the drawn count if any AABB corner is behind the camera
or fails projection. This intentionally avoids misleading wireframes for boxes
that straddle the near plane. Blocks whose projected boxes are completely far
outside the image are also skipped.

## Design notes

The preview highlights the two roles that should remain separate in a renderer:

- Morton blocks are for locality and candidate pruning.
- Per-tile depth sorting is still required for correct alpha blending.

Therefore the wireframes are useful for judging whether a proposed block size
creates spatially compact, cache-friendly regions. They are not a replacement
for the rasterizer's depth order.


