# Garden 3DGS very-fast FILM and depth-assisted interpolation test

## 1. Test target

On the very-fast 2.5-second 3DGS trajectory, compare:

1. Practical-RIFE A6I 0.1.7 / RIFE_HDv3 v4.25
2. FILM Style
3. Depth-assisted geometric warp using four opacity-threshold depth maps

The trajectory is the same 20-view route used in the multi-speed test.

## 2. Trajectory

- Model: `output/garden_images2_30k`
- Training views: `0` to `19`
- Duration: 2.5 seconds
- FPS: 30
- Frame count: 75
- Resolution: 1297 × 840
- Camera path length: 13.8042 m
- Camera path rotation: 199.8383°
- Average per-frame translation: 0.9203 m
- Average per-frame rotation: 13.3226°

## 3. FILM model

- Model: FILM Style
- Source: Hugging Face `akhaliq/frame-interpolation-film-style`
- Local model path: `tmp/film_style_saved_model`
- Input: two RGB frames + timestep
- Output: intermediate RGB frame

FILM output video:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/film/ground_truth_vs_film.mp4
```

FILM metrics:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/film/film_metrics.csv
```

## 4. Depth-assisted interpolation

Depth maps were rendered for four opacity thresholds:

```text
0.2
0.5
0.8
1.0
```

For each threshold, the depth map records the view-space depth of the Gaussian that causes the accumulated opacity to first cross that threshold.

Output directories:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_maps/depth_0_2
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_maps/depth_0_5
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_maps/depth_0_8
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_maps/depth_1_0
```

Camera poses:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_maps/camera_poses.json
```

Depth-assisted videos:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_assisted/ground_truth_vs_depth_0_2.mp4
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_assisted/ground_truth_vs_depth_0_5.mp4
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_assisted/ground_truth_vs_depth_0_8.mp4
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_assisted/ground_truth_vs_depth_1_0.mp4
```

Depth-assisted metrics:

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/depth_assisted/depth_assisted_metrics.csv
```

## 5. Results

### 5.1 Overall

| Method | Mean PSNR ↑ | Mean SSIM ↑ | Mean LPIPS ↓ |
|---|---:|---:|---:|
| Practical-RIFE A6I | 24.243 | 0.6688 | 0.1232 |
| FILM Style | 22.201 | 0.5984 | 0.1549 |

### 5.2 Depth-assisted by threshold

| Depth threshold | Mean PSNR ↑ | Mean SSIM ↑ | Mean LPIPS ↓ |
|---:|---:|---:|---:|
| 0.2 | 16.558 | 0.2688 | 0.4440 |
| 0.5 | 16.657 | 0.2732 | 0.4380 |
| 0.8 | 16.242 | 0.2763 | 0.4477 |
| 1.0 | 8.805 | 0.0652 | 0.7031 |

## 6. Findings

1. **FILM does not improve this very-fast 3DGS case.**
   - FILM is worse than Practical-RIFE A6I:
     - PSNR drops by about 2.04 dB.
     - SSIM drops by about 0.070.
     - LPIPS increases by about 0.032.

2. **FILM is designed for large natural-image motion, but this trajectory is a large-baseline novel-view problem.**
   - The camera moves about 13.32° per frame.
   - This is beyond the intended use case of a generic RGB VFI model.

3. **Depth-assisted geometric warp is much worse than both VFI models.**
   - The best threshold is 0.5, with mean PSNR 16.657.
   - This is about 7.59 dB below RIFE.

4. **Threshold 1.0 is especially unstable.**
   - It produces the worst result:
     - PSNR 8.805
     - SSIM 0.0652
     - LPIPS 0.7031
   - Exact accumulated opacity 1.0 is difficult to define because the renderer stops when transmittance is below `0.0001`, not exactly zero.

5. **The depth maps are not sufficient as a direct warping prior.**
   - Threshold-based depth maps have holes and discontinuities.
   - They do not provide a dense, reliable surface for occlusion-aware forward warping.
   - Direct geometric warping therefore performs poorly on this very-fast camera path.

## 7. Conclusion

For the very-fast 2.5-second 3DGS trajectory:

> **Practical-RIFE A6I remains the best tested pure-RGB method. FILM is worse. Direct depth-assisted warping using threshold depth maps is much worse.**

The failure is dominated by:

- extreme camera translation and rotation;
- large-baseline novel-view effects;
- disocclusion;
- incomplete depth maps;
- generic VFI models not being trained for 3DGS view interpolation.

For this case, the most reliable solution is still:

```text
interpolate camera pose
→ render the 3DGS model directly
```
