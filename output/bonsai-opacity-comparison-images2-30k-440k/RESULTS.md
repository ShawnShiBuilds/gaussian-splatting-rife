# Bonsai 30k: 3DGS vs. opacity SH (440k Gaussian limit)

## Experiment setup

- Scene: `bonsai`
- Images: `images_2`
- Resolution: `2`
- Training iterations: `30000`
- Maximum Gaussians during densification: `440000`
- Evaluated split: training views
- Matched views: `292`
- Opacity-SH culling threshold: `opacity < 0.001`
- Both models use the original sorted alpha-blending rasterizer.

The densification limit keeps the highest-gradient clone candidates first, then
the highest-gradient split candidates that fit the remaining budget. Original
opacity and size pruning remain enabled, so the final count may be below the
limit and later densification rounds may reuse capacity released by pruning.

## Ground-truth PSNR

| Model | Mean PSNR |
| --- | ---: |
| Original 3DGS | 31.703 dB |
| Opacity SH | 31.336 dB |
| Opacity SH minus original 3DGS | -0.367 dB |

With both models limited to almost identical Gaussian counts, opacity SH is
`0.367 dB` lower than the original scalar-opacity 3DGS on these 292 training
views.

## Gaussian counts

All view-dependent values below are means over the 292 matched cameras.

| Stage | Original 3DGS | Opacity SH |
| --- | ---: | ---: |
| Gaussians stored in model | 439,762 | 439,757 |
| Remaining after frustum culling | 372,403.2 | 383,258.8 |
| Removed by directional opacity culling | N/A | 17,671.9 |
| Remaining after opacity-SH culling | N/A | 365,586.9 |
| Directional opacity cull ratio | N/A | 4.645% |
| Rasterizer nonzero-radius count | 179,399.3 | 190,952.3 |

The opacity-SH threshold removes an average of `17,671.9` Gaussians from the
SH model after frustum culling. Its final mean candidate count is `365,586.9`,
which is `6,816.4` lower than the original 3DGS mean frustum-visible count.

## Comparison with the unlimited run

The earlier independently trained models contained 447,498 original 3DGS
Gaussians and 1,144,375 opacity-SH Gaussians. In that run opacity SH was
`+2.016 dB` higher, but the SH model used about 2.56 times as many stored
Gaussians. Under the shared 440k limit, stored counts differ by only five and
the PSNR difference becomes `-0.367 dB`. This controlled run therefore does
not reproduce the earlier PSNR advantage at a matched Gaussian budget.

## Output files

- `summary.json`: aggregate metrics and Gaussian count stages.
- `per_view.csv`: PSNR and counts for every camera.
- `ground_truth/`: 292 ground-truth images.
- `baseline/`: 292 original 3DGS renders.
- `opacity_sh/`: 292 opacity-SH renders after threshold culling.
- `comparison/`: 292 images laid out as ground truth, original 3DGS, opacity SH, and absolute model difference.

## Model and log paths

- Original 3DGS model: `D:\AIProject\paper\gaussian-splatting-440k\output\bonsai-images2-30k-440k`
- Original 3DGS training log: `D:\AIProject\paper\gaussian-splatting-440k\output\bonsai-images2-30k-440k-training.log`
- Opacity-SH model: `D:\AIProject\paper\gaussian-splatting-opacity-sh\output\bonsai-opacity-sh-images2-30k-440k`
- Opacity-SH stdout log: `D:\AIProject\paper\gaussian-splatting-opacity-sh\output\bonsai-opacity-sh-images2-30k-440k-stdout.log`
- Opacity-SH stderr/progress log: `D:\AIProject\paper\gaussian-splatting-opacity-sh\output\bonsai-opacity-sh-images2-30k-440k-stderr.log`
