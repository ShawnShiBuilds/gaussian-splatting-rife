# 低分辨率 + 超分验证实现与结果

## 1. 实现内容

### 1.1 可配置 2D covariance filter

原始 CUDA rasterizer 中固定使用：

```text
h_var = 0.3
```

现在改为可通过 Python 参数配置：

```text
--raster_filter_variance
```

默认值仍为：

```text
0.3
```

该参数已经传入：

- CUDA forward covariance
- CUDA backward covariance
- `GaussianRasterizationSettings`
- `gaussian_renderer.render`
- `PipelineParams`

对于 1080p 到 540p：

```text
h_var_540 = 0.3 / 2² = 0.075
```

同时补上了原有缺口：

```text
pipe.antialiasing
```

现在也会正确传入 `GaussianRasterizationSettings`。

---

## 2. 验证脚本

新增：

```text
validate_low_resolution.py
```

流程：

```text
渲染 1080p 参考图
        ↓
直接渲染 540p，h_var = 0.3
        ↓
修正渲染 540p，h_var = 0.075
        ↓
两组 540p 图像分别 bilinear 上采样
        ↓
与 1080p 参考图计算 PSNR
        ↓
输出 Gaussian 覆盖统计
```

支持参数：

```text
--reference_width
--low_width
--super_resolution_mode
--split
--max_views
--antialiasing
--opacity_cull_threshold
--raster_filter_variance
```

输出：

```text
psnr_report.json
psnr_report.csv
reference_1080p/
direct_540p/
corrected_540p/
direct_super_resolution/
corrected_super_resolution/
```

---

## 3. Gaussian 丢失统计

`psnr_report.json` 中每个视角记录：

```text
total_gaussians
reference_contributing
direct_contributing
corrected_contributing
direct_coverage_loss_count
corrected_coverage_loss_count
corrected_subpixel_count
reference_radius_mean
direct_radius_mean
corrected_radius_mean
direct_radius_ratio
corrected_radius_ratio
direct_coverage_loss_rate
corrected_coverage_loss_rate
corrected_subpixel_rate
```

这些字段用于判断：

```text
PSNR 下降是否来自协方差修正不合适
还是来自亚像素 Gaussian 在低分辨率离散采样中丢失
```

判定逻辑：

```text
gain_db > 0
    corrected_render_improves

gain_db <= 0 且 corrected_coverage_loss_rate 明显升高
    possible_discrete_gaussian_loss

gain_db <= 0 且 coverage loss 未升高
    possible_covariance_correction_mismatch
```

---

## 4. 单元测试

新增：

```text
tests/test_low_resolution_validation.py
```

覆盖：

- `0.3 / 2² = 0.075`
- 非法 filter variance 和降采样倍率
- PSNR 计算
- bilinear / bicubic / nearest 上采样尺寸
- Gaussian coverage loss 统计
- subpixel 统计
- 诊断分类
- `PipelineParams.raster_filter_variance`
- `render()` 是否传入 `antialiasing` 和 `filter_variance`

测试结果：

```text
17 tests passed
```

包括原有的：

```text
test_gaussian_limit.py
test_opacity_sh.py
```

---

## 5. Garden 模型验证

模型：

```text
D:\AIProject\paper\gaussian-splatting\output\garden_images2_30k
```

数据：

```text
D:\AIProject\paper\gaussian-splatting\data\360_v2\garden
```

使用前 8 个 train 视角：

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe validate_low_resolution.py `
  -s D:\AIProject\paper\gaussian-splatting\data\360_v2\garden `
  -m D:\AIProject\paper\gaussian-splatting\output\garden_images2_30k `
  --images images_2 `
  --output_path output\low_resolution_super_resolution_validation\garden_images2_30k `
  --split train `
  --max_views 8 `
  --reference_width 1080 `
  --low_width 540 `
  --super_resolution_mode bilinear `
  --antialiasing `
  --opacity_cull_threshold 0
```

实际输出尺寸：

```text
1080p: 1080 x 699
540p:  540 x 349
```

原因是按原图宽高比缩放。

---

## 6. 结果

| 指标 | 直接 540p | 修正 540p |
| --- | ---: | ---: |
| 平均 PSNR | 30.485742 dB | 33.005780 dB |
| 平均提升 | - | +2.520038 dB |

8 个视角的 PSNR 提升：

| 视角 | 直接 PSNR | 修正 PSNR | 提升 |
| --- | ---: | ---: | ---: |
| DSC07956.JPG | 30.127151 | 32.539233 | +2.412083 |
| DSC07957.JPG | 30.198152 | 32.676849 | +2.478696 |
| DSC07958.JPG | 30.071364 | 32.572070 | +2.500705 |
| DSC07959.JPG | 30.346280 | 32.884876 | +2.538596 |
| DSC07960.JPG | 30.558166 | 33.093493 | +2.535327 |
| DSC07961.JPG | 30.764529 | 33.345806 | +2.581277 |
| DSC07962.JPG | 30.844573 | 33.396346 | +2.551773 |
| DSC07963.JPG | 30.975710 | 33.537622 | +2.561912 |

---

## 7. Gaussian 丢失统计

模型 Gaussian 总数：

```text
1,153,429
```

平均统计：

| 指标 | 数值 |
| --- | ---: |
| 1080p 有贡献 Gaussian | 444,565.875 |
| 直接 540p 有贡献 Gaussian | 445,326.000 |
| 修正 540p 有贡献 Gaussian | 444,932.125 |
| 直接 540p coverage loss | 230.250 |
| 修正 540p coverage loss | 354.875 |
| 直接 540p coverage loss rate | 0.0514% |
| 修正 540p coverage loss rate | 0.0792% |
| 修正 540p subpixel count | 0 |

结论：

```text
修正后的 coverage loss 只比直接渲染多约 0.028 个百分点。
```

相对于约 44.5 万个有贡献 Gaussian，这个差异非常小。

同时：

```text
mean_gain_db = +2.520038
```

因此本次实验的诊断为：

```text
corrected_render_improves
```

也就是说：

- 没有明显证据表明 PSNR 受亚像素 Gaussian 丢失主导。
- `h_var = 0.075` 的低分辨率修正显著提升了 540p + bilinear 上采样结果与 1080p 渲染图的一致性。

---

## 8. 输出位置

```text
output/low_resolution_super_resolution_validation/garden_images2_30k/
```

主要文件：

```text
psnr_report.json
psnr_report.csv
reference_1080p/
direct_540p/
corrected_540p/
direct_super_resolution/
corrected_super_resolution/
```

`output/` 目录被 `.gitignore` 忽略，因此实验图像和报告保留在本地，不进入 Git。
