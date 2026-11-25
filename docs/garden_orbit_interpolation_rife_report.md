# garden 3DGS Practical-RIFE A6I 插帧测试报告

## 1. 目标

在原有纯 RGB 插帧实验基础上，引入一个更强的通用视频插帧模型：

```text
Practical-RIFE A6I 0.1.7 / RIFE_HDv3 v4.25
```

验证它对 3DGS 环绕序列的插帧效果，并与之前三种纯 RGB 方案对比。

## 2. 测试设置

- 场景：`garden_images2_30k`
- 渲染帧：`analysis_outputs/garden_orbit_interpolation/frames`
- 分辨率：960 × 624
- 帧间角度：2.5°
- 测试间隔：gap=2 / 4 / 8
- 实际角度：5° / 10° / 20°
- 模型：Practical-RIFE A6I 0.1.7
- RIFE 结构：RIFE_HDv3 v4.25
- 推理 scale：2.0（在测试的 0.5 / 1.0 / 2.0 / 4.0 中效果最好）
- 指标：PSNR、SSIM、LPIPS

## 3. 总体结果

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| linear | 18.358 | 0.6046 | 0.2422 |
| flow | 18.794 | 0.6405 | 0.2588 |
| learned_unet | 19.659 | 0.6409 | 0.3210 |
| **Practical-RIFE A6I** | **21.446** | **0.7319** | **0.1542** |

## 4. 按间隔结果

| gap | 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---:|---|---:|---:|---:|
| 2 | linear | 20.094 | 0.6329 | 0.1672 |
| 2 | flow | 20.914 | 0.7172 | 0.1853 |
| 2 | learned_unet | 20.759 | 0.6585 | 0.2802 |
| 2 | **Practical-RIFE A6I** | **25.898** | **0.8534** | **0.0638** |
| 4 | linear | 18.092 | 0.6025 | 0.2407 |
| 4 | flow | 18.803 | 0.6357 | 0.2521 |
| 4 | learned_unet | 19.803 | 0.6422 | 0.3214 |
| 4 | **Practical-RIFE A6I** | **20.760** | **0.7159** | **0.1417** |
| 8 | linear | 16.889 | 0.5783 | 0.3187 |
| 8 | flow | 16.665 | 0.5688 | 0.3390 |
| 8 | learned_unet | 18.414 | 0.6221 | 0.3615 |
| 8 | **Practical-RIFE A6I** | **17.678** | **0.6266** | **0.2572** |

## 5. 结论

1. **Practical-RIFE A6I 明显优于原有三种纯 RGB 插帧方案。**
   - PSNR 提升：约 +1.79 dB；
   - SSIM 提升：约 +0.091；
   - LPIPS 降低：约 0.088。

2. **小间隔效果显著。**
   - gap=2 时 PSNR 达 25.898，SSIM 达 0.8534；
   - 这说明通用 VFI 模型在小位移场景下非常有效。

3. **大间隔仍会退化。**
   - gap=8 时 PSNR 仅 17.678；
   - 说明大视差与遮挡仍超出纯 RGB VFI 的能力范围。

4. **scale=2.0 最好。**
   - 在 0.5 / 1.0 / 2.0 / 4.0 中，scale=2.0 的整体指标最好；
   - 说明对 960×624 输入，使用更高 scale 能改善细节与对齐。

## 6. 输出位置

- RIFE 结果：
  ```text
  analysis_outputs/garden_orbit_interpolation/practical_rife_a6i_scale_2
  ```
- 合并指标：
  ```text
  analysis_outputs/garden_orbit_interpolation/combined_metrics.csv
  ```
- 汇总对比图：
  ```text
  analysis_outputs/garden_orbit_interpolation/combined_summary_sheet.png
  ```

## 7. 运行方式

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe evaluate_practical_rife_interpolation.py `
  --frames_dir analysis_outputs\garden_orbit_interpolation\frames `
  --output_dir analysis_outputs\garden_orbit_interpolation\practical_rife_a6i_scale_2 `
  --scale 2.0
```

依赖：

```text
practical-rife-a6i==0.1.7
torch
lpips
opencv-python
pillow
```

当前环境已通过本地 wheel 安装：

```powershell
python -m pip install --ignore-requires-python --no-deps practical_rife_a6i-0.1.7-py3-none-any.whl
```
