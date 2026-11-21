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
7. Draws the 12 actual cube edges with a repeating 12-color palette.

The AABB is not just a bounding box of Gaussian centers. Each center is expanded
by the requested sigma-level support of its oriented ellipsoid. With the default
`--aabb_sigma 3`, the box conservatively contains the 3-sigma extent used by the
normal 3DGS rasterizer.

The base render is saved as `render.png`, the overlaid preview as
`block_preview.png`, and block metadata as `blocks.json`.

## Real-time interactive viewer

`tools/interactive_block_viewer.py` is the real-time version. It renders each
frame through the Python extension built from
`submodules/diff-gaussian-rasterization`, then overlays the projected block
AABBs with OpenCV. It does not use the SIBR C++ viewer or a separate renderer.

Start it with the Windows launcher or with a trained model directory:

```powershell
.\gs_block_viewer.bat output\bicycle_images_30k_view0_every100_20260824 --block_size 1024
```

Or directly:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\interactive_block_viewer.py `
  output\bicycle_images_30k_view0_every100_20260824 `
  --block_size 1024 `
  --width 1280
```

The viewer supports:

- left-drag orbit, right-drag pan, wheel zoom, and `R` to reset;
- continuous `W`/`S` forward/backward and `A`/`D` left/right movement;
- an interactive block-size slider covering every power of two from 64 through 2,097,152;
- an interactive AABB sigma slider;
- line width and alpha controls;
- block selection with `all` or `0,3-5`;
- prev/next buttons for cameras recorded in `cameras.json`;
- a snapshot button that writes `render.png`, `block_preview.png`, and
  `blocks.json` beneath `<model>/block_preview_interactive`.

For CI-style validation without opening a window:

```powershell
.\gs_block_viewer.bat output\bicycle_images_30k_view0_every100_20260824 --block_size 1024
```

Or directly:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\interactive_block_viewer.py --self-test
D:\AIProject\envs\gaussian_splatting\python.exe tools\interactive_block_viewer.py `
  output\bicycle_images_30k_view0_every100_20260824 --width 960 --smoke
```

The viewer computes Morton order and Gaussian ellipsoid support once, then rebuilds block ranges quickly when the block-size or sigma slider changes.

`gs_block_viewer.bat` passes `--ensure-morton`. Before loading the PLY, the
viewer checks `morton_reorder_report.json` next to the newest point cloud. If
the report is missing or older than the PLY, it rewrites the PLY in stable
Morton order and keeps a `point_cloud_pre_morton.ply` backup on the first
conversion. If the report is current, startup skips the reorder and loads the
already-reordered file directly.

The smoke command loads the newest PLY, builds blocks, renders one frame, and
exits. On the local bicycle model this took about 42 ms for a 960x638 CUDA
rasterization, excluding Python startup and PLY loading.

## Basic usage

```powershell
.\gs_block_viewer.bat output\bicycle_images_30k_view0_every100_20260824 --block_size 1024
```

Or directly:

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

## Related overlap analysis

For a center-only overlap study over block sizes from 2,048 through 2,097,152,
see `docs/morton-block-overlap.md`.

## Design notes

The preview highlights the two roles that should remain separate in a renderer:

- Morton blocks are for locality and candidate pruning.
- Per-tile depth sorting is still required for correct alpha blending.

Therefore the wireframes are useful for judging whether a proposed block size
creates spatially compact, cache-friendly regions. They are not a replacement
for the rasterizer's depth order.
