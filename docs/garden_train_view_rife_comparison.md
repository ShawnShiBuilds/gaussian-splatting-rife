# Garden 3DGS 训练视角轨迹 RIFE 对比实验

## 1. 实验目标

使用 `garden_images2_30k` 3DGS 模型，在 5 个训练视角之间生成平滑连续运动轨迹，并使用 Practical-RIFE A6I 对隔帧序列做插帧，最后生成“真实渲染帧 vs RIFE 插帧帧”的左右对比视频。

## 2. 数据与模型

- 3DGS 模型：`output/garden_images2_30k`
- 训练视角索引：`0, 1, 2, 3, 4`
- 视角图像：
  - `DSC07956.JPG`
  - `DSC07957.JPG`
  - `DSC07958.JPG`
  - `DSC07959.JPG`
  - `DSC07960.JPG`
- 轨迹时长：10 秒
- 帧率：30 FPS
- 总帧数：300
- 分辨率：1297 × 840
- 相机插值方式：
  - 位置线性插值
  - 旋转 SLERP 插值

## 3. 生成流程

### 3.1 渲染 5 个训练视角间的连续轨迹

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\render_continuous_trajectory.py `
  -m output\garden_images2_30k `
  -s data\360_v2\garden `
  --images images_2 `
  --resolution 2 `
  --iteration 30000 `
  --camera_indices 0 1 2 3 4 `
  --duration 10 `
  --fps 30 `
  --linear_speed 1 `
  --angular_speed 30 `
  --output_dir analysis_outputs\garden_train_view_rife_comparison\ground_truth
```

输出：

```text
analysis_outputs/garden_train_view_rife_comparison/ground_truth/frames
analysis_outputs/garden_train_view_rife_comparison/ground_truth/trajectory.mp4
analysis_outputs/garden_train_view_rife_comparison/ground_truth/metadata.json
```

### 3.2 使用 Practical-RIFE A6I 插帧

测试配置：

- 输入帧间隔：`stride = 2`
- 每两个输入帧之间插 1 帧
- RIFE scale：`2.0`
- 输出帧率：30 FPS
- 输出帧数：300

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe tools\compare_rife_trajectory.py `
  --input_dir analysis_outputs\garden_train_view_rife_comparison\ground_truth `
  --output_dir analysis_outputs\garden_train_view_rife_comparison\rife `
  --stride 2 `
  --scale 2.0 `
  --fps 30
```

输出：

```text
analysis_outputs/garden_train_view_rife_comparison/rife/rife_frames
analysis_outputs/garden_train_view_rife_comparison/rife/comparison_frames
analysis_outputs/garden_train_view_rife_comparison/rife/ground_truth_vs_rife.mp4
analysis_outputs/garden_train_view_rife_comparison/rife/rife_metrics.csv
analysis_outputs/garden_train_view_rife_comparison/rife/summary.json
```

## 4. 对比视频

对比视频路径：

```text
analysis_outputs/garden_train_view_rife_comparison/rife/ground_truth_vs_rife.mp4
```

画面布局：

```text
左半边：3DGS Ground Truth
右半边：Practical-RIFE A6I
```

视频参数：

| 项目 | 数值 |
|---|---:|
| 宽度 | 2594 |
| 高度 | 840 |
| 帧率 | 30 FPS |
| 时长 | 10 秒 |
| 帧数 | 300 |

## 5. 插帧质量指标

对 149 个 RIFE 插值帧与真实渲染中间帧计算指标：

| 指标 | 数值 |
|---|---:|
| 平均 PSNR | 33.0066 dB |
| 平均 SSIM | 0.9436 |
| 平均 LPIPS | 0.0521 |

说明：

- 本次轨迹为相邻训练视角间的平滑运动，帧间视差相对较小；
- RIFE 在该设置下质量明显优于此前大间隔环绕轨迹测试；
- 插值帧与真实渲染帧高度接近，整体画面稳定。

## 6. 结论

1. **5 个训练视角间的平滑连续轨迹已成功生成。**
2. **Practical-RIFE A6I 对该轨迹的插帧效果很好。**
   - 平均 PSNR 超过 33 dB；
   - 平均 SSIM 超过 0.94；
   - 平均 LPIPS 约 0.052。
3. **对比视频已生成。**
   - 左侧为真实 3DGS 渲染；
   - 右侧为 RIFE 插帧结果；
   - 可直接逐帧观察插值误差与伪影。
