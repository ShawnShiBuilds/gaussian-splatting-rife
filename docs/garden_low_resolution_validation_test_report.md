# Garden 低分辨率 + 超分验证测试报告

## 1. 测试对象

| 项目 | 内容 |
| --- | --- |
| 场景 | `garden` |
| 数据目录 | `D:\AIProject\paper\gaussian-splatting\data\360_v2\garden` |
| 图像目录 | `images_2` |
| 模型目录 | `D:\AIProject\paper\gaussian-splatting\output\garden_images2_30k` |
| 模型类型 | 原始 scalar-opacity 3DGS |
| Gaussian 总数 | 1,153,429 |
| 加载迭代 | 30,000 |
| 评估视角 | train split 前 8 个视角 |
| GPU | NVIDIA GeForce RTX 3080 |
| Python | 3.10.20 |
| PyTorch | 2.3.1 + CUDA 11.8 |

模型没有 test split，因此本次使用 `--split train` 并限制 `--max_views 8`。

---

## 2. 测试配置

| 配置 | 数值 |
| --- | ---: |
| 参考目标宽度 | 1080 px |
| 低分辨率目标宽度 | 540 px |
| 降采样倍率 | 2.0 |
| 实际参考图尺寸 | 1080 x 699 |
| 实际低分辨率图尺寸 | 540 x 349 |
| 参考渲染 filter variance | 0.3 |
| 直接 540p filter variance | 0.3 |
| 修正 540p filter variance | 0.075 |
| `antialiasing` | true |
| opacity culling 阈值 | 0.0 |
| 超分方法 | bilinear |
| bilinear `align_corners` | `False` |

修正公式：

```text
filter_variance_low =
    filter_variance_high / downsample_factor²

0.075 =
    0.3 / 2²
```

---

## 3. 执行命令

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

---

## 4. 单元测试结果

执行命令：

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe -m unittest discover -s tests -v
```

结果：

```text
Ran 17 tests in 0.629s

OK
```

覆盖内容：

- filter variance 缩放：`0.3 / 2² = 0.075`
- 非法 filter variance 与非法降采样倍率
- PSNR 数值
- nearest / bilinear / bicubic 上采样尺寸
- Gaussian coverage loss 统计
- subpixel 统计
- 诊断分类
- `PipelineParams.raster_filter_variance`
- `render()` 是否正确传入 `antialiasing` 与 `filter_variance`
- 原有 Gaussian limit 测试
- 原有 Opacity-SH PLY round-trip 测试

---

## 5. PSNR 结果

| 指标 | 直接 540p + bilinear | 修正 540p + bilinear |
| --- | ---: | ---: |
| 平均 PSNR | 30.485742 dB | 33.005780 dB |
| 平均提升 | - | +2.520038 dB |

| 视角 | 直接 540p PSNR | 修正 540p PSNR | 提升 | 1080p 有贡献 Gaussian | 直接 540p 有贡献 Gaussian | 修正 540p 有贡献 Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSC07956.JPG | 30.127151 | 32.539233 | +2.412083 | 478,932 | 479,643 | 479,221 |
| DSC07957.JPG | 30.198152 | 32.676849 | +2.478696 | 470,521 | 471,293 | 470,792 |
| DSC07958.JPG | 30.071364 | 32.572070 | +2.500705 | 457,094 | 457,882 | 457,465 |
| DSC07959.JPG | 30.346280 | 32.884876 | +2.538596 | 442,219 | 442,941 | 442,527 |
| DSC07960.JPG | 30.558171 | 33.093509 | +2.535338 | 436,458 | 437,264 | 436,875 |
| DSC07961.JPG | 30.764474 | 33.345814 | +2.581340 | 427,463 | 428,187 | 427,828 |
| DSC07962.JPG | 30.844603 | 33.396286 | +2.551683 | 425,035 | 425,785 | 425,442 |
| DSC07963.JPG | 30.975741 | 33.537602 | +2.561861 | 418,805 | 419,613 | 419,307 |

全部 8 个视角均获得正收益，最低提升为：

```text
+2.412083 dB
```

最高提升为：

```text
+2.581340 dB
```

---

## 6. Gaussian 丢失统计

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
| 修正 540p subpixel count | 0.000 |
| 修正 540p subpixel rate | 0.0000% |
| 修正 540p / 1080p 平均 radius ratio | 0.549915 |

coverage loss 定义：

```text
1080p 中 radii > 0
但 540p 中 radii == 0
的 Gaussian 数量
```

本次结果：

```text
修正 540p coverage loss rate = 0.0792%
直接 540p coverage loss rate = 0.0514%
差值 = 0.0278 个百分点
```

相对每视角约 44 万个有贡献 Gaussian，该差异非常小。

---

## 7. 诊断结论

`psnr_report.json` 中的诊断字段为：

```text
corrected_render_improves
```

结论：

1. 修正 540p 渲染 + bilinear 超分后的平均 PSNR 比直接 540p 提高：

   ```text
   +2.520038 dB
   ```

2. 没有观察到亚像素 Gaussian 大量丢失：

   ```text
   corrected_subpixel_count = 0
   ```

3. 修正渲染的 coverage loss 虽略高于直接渲染，但绝对比例很小：

   ```text
   0.0792% vs 0.0514%
   ```

4. 因此本次 PSNR 提升不能归因于 Gaussian 数量变化或渲染采样偶然性，而是主要来自：

   ```text
   h_var = 0.075
   ```

   使 540p 坐标下的 2D covariance 与 1080p 参考渲染折算到 540p 后的 covariance 一致。

---

## 8. 输出文件

报告与图像输出目录：

```text
output/low_resolution_super_resolution_validation/garden_images2_30k/
```

目录结构：

```text
reference_1080p/
direct_540p/
corrected_540p/
direct_super_resolution/
corrected_super_resolution/
psnr_report.json
psnr_report.csv
```

`output/` 目录被 `.gitignore` 忽略，图像和 JSON 结果保留在本地。

---

## 9. 相关提交

| 仓库 | 提交 |
| --- | --- |
| 主工程 | `a0037f8 feat: validate corrected low-resolution rendering` |
| rasterizer 子模块 | `c9500c6 feat: make rasterizer filter variance configurable` |

相关设计文档：

```text
docs/low_resolution_super_resolution_validation.md
docs/low_resolution_validation_implementation.md
docs/low_resolution_covariance_opacity_analysis.md
```
