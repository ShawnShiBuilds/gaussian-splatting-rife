# Garden 3DGS 20 视角多速度 RIFE 插帧对比实验

## 1. 实验目标

选择 20 个训练视角，在相同相机路径上生成 4 种运动速度的 3DGS 连续渲染序列；对每种速度使用 Practical-RIFE A6I 进行隔帧插值，并生成左右对比视频，用于逐个检查帧间变化逐渐增大时 RIFE 插帧效果的退化情况。

## 2. 3DGS 场景与训练视角

- 模型：`output/garden_images2_30k`
- 训练视角索引：`0` 到 `19`
- 对应图像：
  - `DSC07956.JPG`
  - `DSC07957.JPG`
  - `DSC07958.JPG`
  - `DSC07959.JPG`
  - `DSC07960.JPG`
  - `DSC07961.JPG`
  - `DSC07962.JPG`
  - `DSC07963.JPG`
  - `DSC07964.JPG`
  - `DSC07965.JPG`
  - `DSC07966.JPG`
  - `DSC07967.JPG`
  - `DSC07968.JPG`
  - `DSC07969.JPG`
  - `DSC07970.JPG`
  - `DSC07971.JPG`
  - `DSC07972.JPG`
  - `DSC07973.JPG`
  - `DSC07974.JPG`
  - `DSC07975.JPG`
- 相机插值：
  - 位置：线性插值
  - 旋转：SLERP 插值
- 分辨率：1297 × 840
- 帧率：30 FPS
- 路径总长度：13.8042 m
- 路径总旋转：199.8383°

## 3. 运动速度设置

| 标签 | 轨迹时长 | 总帧数 | 平均每帧位移 | 平均每帧旋转 |
|---|---:|---:|---:|---:|
| slow | 20 秒 | 600 | 0.0230 m | 0.333° |
| medium | 10 秒 | 300 | 0.0460 m | 0.666° |
| fast | 5 秒 | 150 | 0.0920 m | 1.333° |
| very fast | 2.5 秒 | 75 | 0.1841 m | 2.665° |
| extremely fast | 1.25 秒 | 38 | 0.3681 m | 5.329° |
| ultra fast | 0.5 秒 | 15 | 0.9203 m | 13.323° |

这些设置保持相机路径完全一致，只改变总时长，因此帧间相机位移按比例增大。

## 4. RIFE 插帧设置

- 模型：Practical-RIFE A6I 0.1.7
- RIFE_HDv3 v4.25
- 输入帧间隔：`stride = 2`
- 每两个输入帧之间插 1 帧
- RIFE scale：`2.0`
- 输出帧率：30 FPS
- 输出帧数与原始 3DGS 渲染序列一致

## 5. 对比视频

| 标签 | 对比视频路径 |
|---|---|
| slow | `analysis_outputs/garden_train_view_speed_rife/speed_20s/rife/ground_truth_vs_rife.mp4` |
| medium | `analysis_outputs/garden_train_view_speed_rife/speed_10s/rife/ground_truth_vs_rife.mp4` |
| fast | `analysis_outputs/garden_train_view_speed_rife/speed_5s/rife/ground_truth_vs_rife.mp4` |
| very fast | `analysis_outputs/garden_train_view_speed_rife/speed_2_5s/rife/ground_truth_vs_rife.mp4` |
| extremely fast | `analysis_outputs/garden_train_view_speed_rife/speed_1_25s/rife/ground_truth_vs_rife.mp4` |
| ultra fast | `analysis_outputs/garden_train_view_speed_rife/speed_0_5s/rife/ground_truth_vs_rife.mp4` |

每个视频画面布局：

```text
左半边：3DGS Ground Truth
右半边：Practical-RIFE A6I
```

视频参数：

- 分辨率：2594 × 840
- 帧率：30 FPS
- 时长：对应各自速度设置
- 帧数：600 / 300 / 150 / 75 / 38 / 15

## 6. 插帧质量指标

| 标签 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ | 最低 PSNR |
|---|---:|---:|---:|---:|
| slow | 32.390 | 0.9305 | 0.0637 | 26.343 |
| medium | 31.232 | 0.9123 | 0.0678 | 24.266 |
| fast | 28.347 | 0.8308 | 0.0840 | 18.458 |
| very fast | 24.243 | 0.6688 | 0.1232 | 18.166 |
| extremely fast | 18.645 | 0.3367 | 0.2725 | 16.058 |
| ultra fast | 15.713 | 0.2599 | 0.5100 | 15.335 |

## 7. 结论

1. **slow（20 秒）**
   - 平均 PSNR 32.390，SSIM 0.9305，LPIPS 0.0637；
   - RIFE 插帧效果较好；
   - 大部分中间帧与真实渲染帧高度接近。

2. **medium（10 秒）**
   - 平均 PSNR 31.232，SSIM 0.9123，LPIPS 0.0678；
   - 质量略有下降；
   - 视差和遮挡开始造成轻微误差。

3. **fast（5 秒）**
   - 平均 PSNR 28.347，SSIM 0.8308，LPIPS 0.0840；
   - 帧间变化明显增大；
   - 插帧开始出现可观察的结构错位、边缘模糊和遮挡误差。

4. **very fast（2.5 秒）**
   - 平均 PSNR 24.243，SSIM 0.6688，LPIPS 0.1232；
   - 相机每帧旋转约 2.665°；
   - RIFE 明显退化；
   - 大视差和新视角遮挡导致插帧错误明显增加。

总体结论：

> 随着相机运动速度增加，帧间视差和遮挡变化线性增大，RIFE 插帧质量显著下降。20 秒慢速轨迹效果最好；2.5 秒轨迹已经明显退化；1.25 秒和 0.5 秒轨迹完全超出纯 RGB 插帧的可靠范围。

## 8. 输出位置

- 6 个对比视频：
  ```text
  analysis_outputs/garden_train_view_speed_rife/*/rife/ground_truth_vs_rife.mp4
  ```
- 6 个指标 CSV：
  ```text
  analysis_outputs/garden_train_view_speed_rife/*/rife/rife_metrics.csv
  ```
- 汇总指标：
  ```text
  analysis_outputs/garden_train_view_speed_rife/summary.csv
  analysis_outputs/garden_train_view_speed_rife/summary.json
  ```
- 6 速度对比图：
  ```text
  analysis_outputs/garden_train_view_speed_rife/summary_sheet.png
  ```

## 9. 复现命令

### slow

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 20 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_20s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_20s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_20s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

### medium

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 10 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_10s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_10s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_10s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

### fast

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 5 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_5s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_5s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_5s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

### very fast

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 2.5 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_2_5s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_2_5s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_2_5s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

## 10. 极高速补充结果

### extremely fast，1.25 秒

- 总帧数：38
- 平均每帧位移：0.3681 m
- 平均每帧旋转：5.329°
- 平均 PSNR：18.645
- 平均 SSIM：0.3367
- 平均 LPIPS：0.2725
- 最低 PSNR：16.058
- 对比视频：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_1_25s/rife/ground_truth_vs_rife.mp4
  ```

### ultra fast，0.5 秒

- 总帧数：15
- 平均每帧位移：0.9203 m
- 平均每帧旋转：13.323°
- 平均 PSNR：15.713
- 平均 SSIM：0.2599
- 平均 LPIPS：0.5100
- 最低 PSNR：15.335
- 对比视频：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_0_5s/rife/ground_truth_vs_rife.mp4
  ```

结论：

> 1.25 秒轨迹的平均每帧旋转达到约 5.33°，RIFE 已完全进入大视差失败区；0.5 秒轨迹的平均每帧旋转约 13.32°，插帧结果与真实渲染帧差异非常大，纯 RGB 插帧不再可用。

### extremely fast 复现命令

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 1.25 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_1_25s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_1_25s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_1_25s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

### ultra fast 复现命令

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 `
  --duration 0.5 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_0_5s
```

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_speed_rife\speed_0_5s `
  --output_dir analysis_outputs\garden_train_view_speed_rife\speed_0_5s\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```
