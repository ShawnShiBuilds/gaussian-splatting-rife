# Garden 3DGS 深度分层 RIFE 插帧测试

## 1. 实验目标

验证如果只用深度图区分前景和背景，然后分别对前景、背景执行 RIFE 插帧，再融合结果，是否能改善 very fast 模式下的插帧质量。

## 2. 实验数据

- 轨迹：`speed_2_5s`
- 时长：2.5 秒
- 帧数：75
- 插值帧：37
- 平均每帧旋转：约 13.32°
- 深度图：阈值 0.5
- 深度分层方法：按深度阈值二分为前景/背景
- 插值模型：Practical-RIFE A6I
- RIFE scale：2.0

## 3. 分层方法

1. 使用阈值 0.5 深度图。
2. 根据深度 split 值划分：
   - `depth < split`：前景
   - `depth >= split`：背景
3. 使用软过渡 sigmoid mask。
4. 对左右两帧分别拆成：
   - 前景层
   - 背景层
5. 分别对前景层和背景层调用 RIFE。
6. 使用目标帧深度 mask 融合前景和背景结果。

测试的 split 值：

```text
5.0
6.8
7.0
9.0
```

## 4. 测试结果

| 方法 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ |
|---|---:|---:|---:|
| 原始 RIFE | 24.243 | 0.6688 | 0.1232 |
| 分层 RIFE, split=5.0 | 18.018 | 0.6224 | 0.1665 |
| 分层 RIFE, split=6.8 | 21.142 | 0.6429 | 0.1499 |
| 分层 RIFE, split=7.0 | 21.985 | 0.6364 | 0.1526 |
| 分层 RIFE, split=9.0 | 20.259 | 0.6298 | 0.1558 |

## 5. 结果分析

1. **所有分层方案都低于原始 RIFE。**
   - 最好的 split=7.0 也只有 21.985 PSNR；
   - 比原始 RIFE 低约 2.26 dB。

2. **SSIM 和 LPIPS 同样下降。**
   - 原始 RIFE：SSIM 0.6688，LPIPS 0.1232；
   - 最好分层方案：SSIM 0.6364，LPIPS 0.1526。

3. **split=7.0 是测试中最好的分层点。**
   - 深度分布中位数约为 6.8；
   - split=7.0 接近中位深度，因此前景/背景像素分布较均衡。
   - split=5.0 和 split=9.0 都明显更差。

4. **主要失败原因不是没有深度，而是分层方式太粗糙。**
   - 每个层内部仍然包含复杂的深度连续变化；
   - 前景/背景边界处存在遮挡和不连续；
   - 背景层仍然会在前景孔洞中产生错误纹理；
   - 前景层和背景层分别插值后再融合，会破坏 RIFE 在整图上估计出的连续光流。

## 6. 输出位置

- 测试脚本：
  ```text
  tools/evaluate_layered_depth_rife.py
  ```
- 汇总结果：
  ```text
  analysis_outputs/garden_train_view_speed_rife/speed_2_5s/layered_method_summary.json
  ```

### split=7.0

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/layered_depth_split_7
```

### split=6.8

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/layered_depth_median_6_8
```

### split=9.0

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/layered_depth_split_9
```

### split=5.0

```text
analysis_outputs/garden_train_view_speed_rife/speed_2_5s/layered_depth_split_5
```

## 7. 结论

> **仅用深度区分前后背景并做两层 RIFE 插帧，不能改善 very fast 3DGS 插帧结果；反而比直接 RIFE 更差。**

原因：

1. 深度只用于划分前景/背景，没有真正解决几何投影和遮挡。
2. 每层内部仍存在视差。
3. 分层边界会引入新的融合伪影。
4. 原始 RIFE 对整幅图的光流建模更连续，人工拆层破坏了这种连续性。

如果要真正利用深度，需要：

```text
前景/背景分别做几何 warp
+ 遮挡 mask
+ 分层光流约束
+ 神经网络 refinement
```

单纯拆成两层再分别 RIFE，不足以解决大视差问题。
