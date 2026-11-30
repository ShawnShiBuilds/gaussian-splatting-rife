# Garden 3DGS RAFT-flow RIFE + Difix3D 后处理测试报告

## 1. 测试目标

在 `speed_2_5s` 极快速 3DGS 轨迹上完成两件事：

1. 使用 RAFT 光流辅助 RIFE 插帧，并测试效果；
2. 将原始 3DGS 渲染帧和 RAFT-flow RIFE 插帧帧分别送入 Difix3D 后处理，生成左右对比视频。

## 2. 数据与模型

- 轨迹：`speed_2_5s`
- 时长：2.5 秒
- 帧率：30 FPS
- 总帧数：75
- 插值帧数：37
- 分辨率：1297 × 840
- 平均每帧旋转：约 13.32°
- RIFE：Practical-RIFE A6I 0.1.7 / RIFE_HDv3 v4.25
- 光流：RAFT-large
- Difix3D：本地 `nvidia/difix` checkpoint
- Difix3D 推理精度：FP16
- Difix3D 单帧耗时：约 1.03–1.04 秒

## 3. 光流辅助 RIFE 方法

测试了三种方法：

1. **RIFE baseline**
   - 直接输入原始前后两帧。
2. **flow_warp**
   - RAFT 计算双向光流；
   - 将左右两帧分别 warp 到中间时刻；
   - 取两个 warp 结果的平均值。
3. **flow_rife**
   - RAFT 计算双向光流；
   - 将左右两帧分别 warp 到中间时刻；
   - 再把 warp 后的两帧送入 RIFE。

## 4. 光流辅助 RIFE 结果

| 方法 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ |
|---|---:|---:|---:|
| RIFE | 24.243 | 0.6688 | 0.1231 |
| flow_warp | 16.384 | 0.2644 | 0.4508 |
| flow_rife | 19.105 | 0.4757 | 0.2827 |

结论：

> **RAFT 光流辅助没有提升 RIFE，反而显著降低质量。**  
> `flow_rife` 相比原始 RIFE 下降约 5.14 dB。

原因：

1. 极快速相机运动导致 RAFT 光流本身不稳定；
2. 大视差和遮挡使双向 warp 产生空洞；
3. warp 后图像已经偏离自然图像分布，RIFE 对这种输入不如对原始帧稳定；
4. RIFE 自身的中间光流估计在该场景中比 RAFT 更适合。

## 5. Difix3D 后处理

分别对以下两组帧执行 Difix3D：

1. 原始 3DGS 渲染帧；
2. RAFT-flow RIFE 插帧后的完整 75 帧。

输出目录：

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix3d_original
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix3d_flow_rife
```

## 6. Difix3D 后处理指标

以原始 3DGS Ground Truth 为参考：

| 输出 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ |
|---|---:|---:|---:|
| Difix3D original | 24.525 | 0.6799 | 0.1571 |
| Difix3D RAFT-flow RIFE | 21.574 | 0.5492 | 0.2195 |

说明：

- Difix3D 是感知增强模型，目标是去除 3D 重建伪影、提升锐度和细节；
- PSNR/SSIM 不一定代表视觉效果提升；
- Difix3D 对 RAFT-flow RIFE 的数值指标有明显改善：
  - PSNR 从 19.105 提升到 21.574；
  - LPIPS 从 0.2827 降低到 0.2195；
- 但 Difix3D 后的 RAFT-flow RIFE 仍不如原始 RIFE。

## 7. 对比视频

### 1. 原始 3DGS vs Difix3D

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_comparison_videos/original_3dgs_vs_difix3d.mp4
```

画面布局：

```text
左半边：Original 3DGS
右半边：Difix3D 3DGS
```

### 2. RAFT-flow RIFE vs Difix3D RAFT-flow RIFE

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_comparison_videos/flow_rife_vs_difix3d.mp4
```

画面布局：

```text
左半边：RAFT-flow RIFE
右半边：Difix3D RAFT-flow RIFE
```

## 8. 输出文件

- 光流辅助 RIFE 指标：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_2_5s/flow_assisted_rife/flow_assisted_metrics.csv
  ```
- 光流辅助 RIFE 汇总：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_2_5s/flow_assisted_rife/summary.json
  ```
- Difix3D 后处理指标：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_evaluation/difix_metrics.csv
  ```
- Difix3D 后处理汇总：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_evaluation/summary.json
  ```

## 9. 结论

1. **RAFT 光流辅助 RIFE 在该极快速 3DGS 轨迹上没有收益。**
2. **Difix3D 能明显改善 RAFT-flow RIFE 的视觉和数值质量。**
3. **但 Difix3D 后的 RAFT-flow RIFE 仍不如原始 RIFE。**
4. **如果要追求最佳结果，仍应使用：**
   ```text
   直接插值相机位姿
   → 3DGS 渲染
   → 可选 Difix3D 后处理
   ```

## 10. 补充：RIFE + Difix3D 对比

已补充生成 **原始 RIFE vs Difix3D RIFE** 的对比视频。

### 后处理输出

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix3d_rife
```

### 对比视频

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_comparison_videos/rife_vs_difix3d.mp4
```

画面布局：

```text
左半边：RIFE
右半边：Difix3D RIFE
```

### 指标

以原始 3DGS Ground Truth 为参考：

| 方法 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ |
|---|---:|---:|---:|
| RIFE | 24.243 | 0.6688 | 0.1231 |
| Difix3D RIFE | 23.383 | 0.6130 | 0.1740 |

### 结论

Difix3D 后处理会让 RIFE 的数值指标下降：

- PSNR 下降约 `0.86 dB`
- SSIM 下降约 `0.056`
- LPIPS 上升约 `0.051`

但 Difix3D 的目标是感知增强，主要作用是：

- 增强纹理；
- 去除 3D 重建模糊；
- 提升细节清晰度；
- 改善视觉观感。

因此数值下降不一定代表视觉变差，建议直接查看对比视频：

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/difix_comparison_videos/rife_vs_difix3d.mp4
```
