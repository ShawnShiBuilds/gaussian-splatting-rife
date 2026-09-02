# Trained 3DGS Gaussian pixel coverage

## Definition

A Gaussian covers pixel `p` when its individual pre-occlusion alpha satisfies
`opacity * exp(-0.5 * d^T Q d) >= 1/255`, exactly matching the alpha rejection
threshold in `cuda_rasterizer/forward.cu`. Pixels are counted at integer centers and
clipped to the rendered image. The denominator is all visible Gaussian-camera pairs
(`radii > 0`). Occlusion/early transmittance termination is intentionally excluded.

The continuous alpha-area column is the unclipped analytic ellipse area
`2*pi*ln(opacity*255)*sqrt(det(Sigma_2D))`. The 3-sigma column is the common
opacity-independent area `9*pi*sqrt(det(Sigma_2D))`.

## Sampling

- Iteration: `30000`.
- Cameras per model: `20` uniformly spaced cameras (`0` means all).
- Dataset family: Mip-NeRF 360, trained with `images_2` and `resolution=2`.
- Rasterizer antialiasing: disabled, matching the saved training configuration.
- Model means are weighted by visible Gaussian-camera pairs, not equally by camera.

## Results

| Model | Resolution | Gaussians | Mean visible/view | Mean support pixels | View range | Analytic alpha area | 3-sigma area |
|---|---:|---:|---:|---:|---:|---:|---:|
| bicycle_images2_30k | 1236x822 | 1,175,596 | 347,582 | 152.426 | 124.8-208.0 | 773.175 | 1063.180 |
| bonsai_images2_30k | 780x520 | 447,498 | 156,110 | 164.662 | 131.5-242.2 | 869.713 | 1118.614 |
| counter_images2_30k | 779x519 | 387,407 | 185,831 | 186.095 | 138.9-290.1 | 601.941 | 729.857 |
| garden_images2_30k | 1297x840 | 1,153,429 | 401,127 | 144.258 | 117.2-170.3 | 323.799 | 401.672 |
| kitchen_images2_30k | 779x520 | 523,893 | 301,740 | 113.353 | 87.4-150.8 | 410.982 | 588.697 |
| room_images2_30k | 778x519 | 429,195 | 113,238 | 254.296 | 193.9-555.4 | 1225.015 | 1403.129 |
| stump_images2_30k | 1244x825 | 1,185,918 | 200,491 | 202.449 | 154.6-389.1 | 1710.466 | 2450.518 |

Across all models, the visible-pair-weighted mean is `161.022` pixels.
Total analysis runtime: `46.7` seconds.

`summary.csv` contains model aggregates and `per_view.csv` contains every sampled camera.
