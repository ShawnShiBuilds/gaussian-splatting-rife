# Center-AABB overlap of Morton-sorted blocks

This report measures how much the world-space AABBs of fixed-size Morton blocks
overlap after Gaussians are sorted by their centers.

The analysis intentionally uses **Gaussian centers only**. It does not expand
AABBs by ellipsoid support and does not use projected footprints. That isolates
the spatial locality of the 1D Morton row ranges from rasterization effects.

## Command

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\analyze_morton_block_overlap.py `
  output\bicycle_images_30k_view0_every100_20260824\point_cloud\iteration_7000\point_cloud.ply `
  --output_dir analysis_outputs\morton_block_overlap\bicycle_images_30k_view0_every100_20260824
```

Default block sizes are every power of two from 2,048 through 2,097,152.

## Summary

| Block size | Blocks | Overlapping pairs | Mean partners | Max partners | Pairwise volume overlap | Mean per-block overlap |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1,473 | 13,676 / 1,084,128 | 18.57 | 1,133 | 117.8% | 818.9% |
| 4,096 | 737 | 6,479 / 271,216 | 17.58 | 587 | 112.2% | 774.5% |
| 8,192 | 369 | 3,143 / 67,896 | 17.04 | 325 | 104.2% | 765.5% |
| 16,384 | 185 | 1,443 / 17,020 | 15.60 | 162 | 96.9% | 694.9% |
| 32,768 | 93 | 665 / 4,278 | 14.30 | 81 | 85.8% | 658.4% |
| 65,536 | 47 | 274 / 1,081 | 11.66 | 40 | 72.9% | 547.7% |
| 131,072 | 24 | 114 / 276 | 9.50 | 21 | 58.7% | 447.1% |
| 262,144 | 12 | 43 / 66 | 7.17 | 11 | 42.7% | 339.8% |
| 524,288 | 6 | 15 / 15 | 5.00 | 5 | 36.2% | 231.9% |
| 1,048,576 | 3 | 3 / 3 | 2.00 | 2 | 19.0% | 92.2% |
| 2,097,152 | 2 | 1 / 1 | 1.00 | 1 | 17.8% | 37.0% |

Percentages can exceed 100% because a single block may overlap many other
blocks at the same time. `Pairwise volume overlap` is:

```text
sum of pairwise overlap volumes / sum of block volumes
```

`Mean per-block overlap` is:

```text
mean over blocks of (sum of overlap volumes involving that block / own volume)
```

Both are overlap-intensity indicators, not bounded occupancy fractions.

## Interpretation

- Every tested block size has at least one positive-volume AABB overlap.
- At 2,048 Gaussians per block, the average block overlaps about 18.6 other
  blocks, and the worst block overlaps 1,133 others.
- At 2,097,152 Gaussians per block, only two blocks remain, and they still
  overlap once.
- Overlap decreases as block size increases, but it never disappears.
- Center-only Morton blocks are therefore not perfectly spatially disjoint.
  They are better treated as spatially clustered, not as a strict 3D grid.

This means Morton blocks are useful for locality and candidate pruning, but a
renderer cannot assume a block AABB maps to an exclusive region of world space.

## Chart\n\n`analysis_outputs\\morton_block_overlap\\bicycle_images_30k_view0_every100_20260824\\overlap_summary.png`\nshows the mean overlapping-partner count and pairwise overlap-volume ratio for\nall tested block sizes.\n\n## Output files

The analysis writes:

```text
analysis_outputs\morton_block_overlap\bicycle_images_30k_view0_every100_20260824\summary.csv
analysis_outputs\morton_block_overlap\bicycle_images_30k_view0_every100_20260824\blocks_<size>.csv
analysis_outputs\morton_block_overlap\bicycle_images_30k_view0_every100_20260824\overlap_report.json
```

`summary.csv` contains one row per block size.
`blocks_<size>.csv` contains per-block AABBs, volumes, overlap partner counts,
overlap volumes, overlap ratios, and strongest overlap partner.

