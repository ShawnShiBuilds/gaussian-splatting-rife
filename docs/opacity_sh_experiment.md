# Opacity SH experiment

This branch keeps the original sorted 3DGS rasterizer and replaces each scalar opacity logit with a one-channel spherical-harmonic function. For a camera at `c` and Gaussian center `x`, the renderer evaluates opacity along the normalized `x - c` direction and then applies `sigmoid`.

## Behavior

- Fresh models store opacity in `opacity_dc_*` and `opacity_rest_*` PLY fields.
- `opacity` remains in saved PLY files as a legacy DC-logit field for third-party readers. The SH fields are authoritative.
- Existing scalar-opacity 3DGS PLY files load without conversion work. They are identified as baseline models and render with frustum culling only.
- Offline rendering defaults to a view-dependent opacity threshold of `0.001` for opacity-SH models. Scalar models ignore this threshold.
- Training uses a threshold of `0.0`, so low-opacity SH coefficients continue receiving gradients. Densification pruning uses a conservative all-direction SH upper bound.
- The CUDA rasterizer, depth ordering, and alpha blending remain unchanged.

## Train matching models

Run the baseline from the original `gaussian-splatting` checkout:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe train.py `
  -s D:\AIProject\paper\gaussian-splatting\data\360_v2\bonsai `
  -m D:\AIProject\paper\outputs\bonsai-3dgs `
  --images images_8 --eval
```

Run opacity SH from this worktree with the same scene, image scale, split, seed behavior, iteration count, and optimization arguments:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe train.py `
  -s D:\AIProject\paper\gaussian-splatting\data\360_v2\bonsai `
  -m D:\AIProject\paper\outputs\bonsai-opacity-sh `
  --images images_8 --eval
```

## Per-model render counts

`render.py` writes `gaussian_counts.json` and `gaussian_counts.csv` beside each rendered split:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe render.py `
  -s D:\AIProject\paper\gaussian-splatting\data\360_v2\bonsai `
  -m D:\AIProject\paper\outputs\bonsai-opacity-sh `
  --images images_8 --eval --skip_train `
  --opacity_cull_threshold 0.001
```

The count fields are:

| Field | Meaning |
| --- | --- |
| `total` | All Gaussians stored in the model. |
| `frustum_visible` | Gaussians passing camera-frustum culling. |
| `opacity_pass` | Gaussians passing the direction-opacity threshold, including points outside the frustum. |
| `render_candidates` | Intersection of the frustum and opacity masks sent to the sorted rasterizer. |
| `rasterized` | Candidates assigned a nonzero projected radius by the rasterizer. |
| `opacity_culled_in_frustum` | Frustum-visible Gaussians removed only by the opacity threshold. |

## Side-by-side comparison

Compare both trained models on cameras matched by image name:

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe compare_opacity_models.py `
  -s D:\AIProject\paper\gaussian-splatting\data\360_v2\bonsai `
  --images images_8 --eval `
  --baseline_model D:\AIProject\paper\outputs\bonsai-3dgs `
  --opacity_sh_model D:\AIProject\paper\outputs\bonsai-opacity-sh `
  --output D:\AIProject\paper\outputs\bonsai-opacity-comparison `
  --split test --opacity_cull_threshold 0.001
```

The output contains ground-truth images, baseline renders, opacity-SH renders, `ground truth | baseline | opacity SH | absolute model difference` images, `per_view.csv`, and `summary.json`. `baseline_psnr_gt` and `sh_psnr_gt` measure each render against the same ground-truth image. The report also retains model-to-model PSNR and SSIM as secondary diagnostics.

`summary.json` includes a compact `gaussian_count_stages` section. It reports each model's stored Gaussian count, the mean count remaining after frustum culling, and, for opacity SH, both the mean count removed by the directional threshold and the mean final render-candidate count. `psnr_gt` reports the two mean ground-truth PSNR values and their difference.

Use `sh_opacity_culled` and `sh_opacity_cull_ratio` to measure the opacity-SH model's additional directional culling. `cross_model_candidate_difference` also reflects any difference in total learned Gaussian count between the independently trained models, so it should not be attributed solely to opacity culling.
