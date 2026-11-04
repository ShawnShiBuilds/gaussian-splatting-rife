# 原始 3DGS 低分辨率 + 超分验证方案

## 1. 目标

本方案只讨论：

```text
低分辨率渲染结果 + 超分
```

目标是让它更接近高分辨率渲染图像。

不再讨论 area downsample，也不把“高分辨率渲染后降采样”作为参考。

---

## 2. 评估对象

使用同一份训练完成的原始 3DGS 模型。

需要固定的条件：

- 同一模型文件。
- 同一场景。
- 同一相机视角列表。
- 同一 train/test split。
- 同一随机种子。
- 同一背景颜色。
- 同一 `opacity_cull_threshold`。
- 同一 `antialiasing` 设置。
- 不修改 3D Gaussian 参数。
- 不修改 SH。
- 不修改深度排序。
- 超分模型或超分算法固定，不针对某一组结果单独调参。

推荐先使用 test split，避免训练视角带来的过拟合影响。

---

## 3. 四组结果

### 3.1 1080p 参考图

使用本工程渲染 1080p 图像。

记为：

```text
R_1080
```

它是后续 PSNR 的参考图。

### 3.2 直接 540p 图像

使用同一模型、同一视角，直接把渲染分辨率降到 540p。

记为：

```text
R_540_direct
```

不做额外低分辨率修正。

### 3.3 修正 540p 图像

使用同一模型、同一视角，渲染 540p，但加入低分辨率协方差修正。

记为：

```text
R_540_corrected
```

修正内容见第 4 节。

### 3.4 超分结果

对 `R_540_direct` 和 `R_540_corrected` 分别执行同一个超分算法，得到 1080p 图像。

记为：

```text
SR(R_540_direct)
SR(R_540_corrected)
```

超分算法可以是：

- 固定的插值方法，例如 bicubic。
- 固定的超分网络。
- 固定的外部超分工具。

关键要求是：

```text
两组 540p 图像必须使用完全相同的超分算法、参数、随机种子和输入尺寸。
```

不允许只对其中一组调优。

---

## 4. 低分辨率协方差修正

### 4.1 当前工程的实际行为

当前 CUDA rasterizer 中，2D covariance 会无条件加上：

```text
h_var = 0.3
```

即：

```text
Sigma_filtered = Sigma + 0.3 * I
```

`antialiasing` 只控制是否做 opacity 归一化：

```text
alpha_filtered =
    alpha
    * sqrt(
        det(Sigma)
        / det(Sigma + 0.3 * I)
      )
```

因此，1080p 渲染实际使用的是：

```text
Sigma_1080_filtered =
    Sigma_1080 + 0.3 * I
```

---

### 4.2 直接 540p 的问题

同一 FOV 下，540p 的投影协方差约为 1080p 的 1/4：

```text
Sigma_540 ≈ Sigma_1080 / 4
```

但直接 540p 渲染仍然加上：

```text
0.3 * I
```

得到：

```text
Sigma_540_direct_filtered =
    Sigma_540 + 0.3 * I
```

而 1080p 参考图换算到 540p 坐标后应为：

```text
Sigma_1080_filtered / 4
=
Sigma_540 + 0.075 * I
```

因此，直接 540p 渲染比 1080p 参考图在 540p 坐标下多加了：

```text
0.3 - 0.075 = 0.225
```

这会导致直接 540p 图像偏糊。

---

### 4.3 修正公式

记降采样倍率为：

```text
r = 2
```

1080p 参考图中的滤波方差折算到 540p 坐标为：

```text
h_var_540_target = 0.3 / r²
```

对于 1080p 到 540p：

```text
h_var_540_target = 0.3 / 4 = 0.075
```

因此，修正 540p 渲染应使用：

```text
Sigma_540_corrected_filtered =
    Sigma_540 + 0.075 * I
```

而不是：

```text
Sigma_540 + 0.3 * I
```

等效地，需要在 540p 渲染时把 rasterizer 内部的 `h_var` 从：

```text
0.3
```

改为：

```text
0.075
```

即：

```text
h_var_low = h_var_high / r²
```

---

### 4.4 opacity 修正

opacity 需要随 covariance 的变化做能量归一化。

当前 rasterizer 的 `antialiasing` 开关已经实现了：

```text
alpha_filtered =
    alpha
    * sqrt(
        det(Sigma)
        / det(Sigma + h_var * I)
      )
```

在本验证中：

- 如果 1080p 参考图启用了 `antialiasing`，修正 540p 也启用。
- 如果 1080p 参考图未启用，修正 540p 也不启用。

不需要在 `antialiasing` 之外再额外手写一层 opacity 修正。

---

## 5. PSNR 评价流程

对每个视角执行：

1. 读取 1080p 参考图 `R_1080`。
2. 读取直接 540p 图 `R_540_direct`。
3. 读取修正 540p 图 `R_540_corrected`。
4. 分别执行同一个超分算法：

   ```text
   SR_direct = SR(R_540_direct)
   SR_corrected = SR(R_540_corrected)
   ```

5. 分别与 `R_1080` 计算 PSNR。

伪代码：

```python
sr_direct = super_resolution(R_540_direct)
sr_corrected = super_resolution(R_540_corrected)

psnr_direct_sr = psnr(sr_direct, R_1080)
psnr_corrected_sr = psnr(sr_corrected, R_1080)

gain_db = psnr_corrected_sr - psnr_direct_sr
```

要求：

- 使用同一超分实现。
- 使用同一随机种子。
- 使用同一输入尺寸和输出尺寸。
- 不做额外裁剪。
- 不做颜色空间转换。
- 不使用有损压缩，输出 PNG。
- 超分后尺寸严格等于 1080p。
- PSNR 计算使用同一实现。

---

## 6. 为什么要额外统计 Gaussian 丢失

只看 PSNR 无法区分以下两种情况：

```text
情况 A：
    协方差修正不合适，导致图像本身变差。

情况 B：
    协方差修正是对的，但 540p 像素中心采样导致亚像素 Gaussian 丢失。
```

因此 PSNR 报告需要额外记录 Gaussian 级别统计。

---

## 7. 需要新增的统计字段

### 7.1 每视角统计

在 `psnr_report.json` 的每个 view 中增加：

```json
{
  "view": "image_name",
  "psnr_direct_sr": 0.0,
  "psnr_corrected_sr": 0.0,
  "gain_db": 0.0,
  "gaussian_stats": {
    "total_gaussians": 0,
    "reference_visible": 0,
    "reference_contributing": 0,
    "direct_visible": 0,
    "direct_contributing": 0,
    "corrected_visible": 0,
    "corrected_contributing": 0,
    "coverage_loss_count": 0,
    "alpha_threshold_loss_count": 0,
    "center_miss_count": 0,
    "subpixel_count": 0,
    "zero_effective_alpha_count": 0,
    "radius_mean_1080": 0.0,
    "radius_mean_540": 0.0,
    "radius_ratio_540_vs_1080": 0.0,
    "alpha_mean_1080": 0.0,
    "alpha_mean_540": 0.0,
    "alpha_ratio_540_vs_1080": 0.0,
    "nearest_center_distance_mean_540": 0.0,
    "nearest_center_distance_max_540": 0.0
  }
}
```

字段含义：

- `total_gaussians`：模型中的 Gaussian 总数。
- `reference_visible`：1080p 中可见的 Gaussian 数。
- `reference_contributing`：1080p 中实际对图像有贡献的 Gaussian 数。
- `direct_visible`：直接 540p 中可见的 Gaussian 数。
- `direct_contributing`：直接 540p 中实际对图像有贡献的 Gaussian 数。
- `corrected_visible`：修正 540p 中可见的 Gaussian 数。
- `corrected_contributing`：修正 540p 中实际对图像有贡献的 Gaussian 数。
- `coverage_loss_count`：在 1080p 有贡献，但在 540p 无贡献的 Gaussian 数。
- `alpha_threshold_loss_count`：在 1080p 中 `alpha >= 1/255`，但在 540p 中 `alpha < 1/255` 的 Gaussian 数。
- `center_miss_count`：在 540p 中，Gaussian 中心到最近像素中心距离大于 `0.5` 的数量。
- `subpixel_count`：在 540p 中投影半径小于 1 个像素的 Gaussian 数。
- `zero_effective_alpha_count`：在 540p 中有效 alpha 为 0 的 Gaussian 数。
- `radius_mean_1080`：1080p 中平均投影半径。
- `radius_mean_540`：540p 中平均投影半径。
- `radius_ratio_540_vs_1080`：二者平均半径之比。
- `alpha_mean_1080`：1080p 中平均 alpha。
- `alpha_mean_540`：540p 中平均 alpha。
- `alpha_ratio_540_vs_1080`：二者平均 alpha 之比。
- `nearest_center_distance_mean_540`：540p 中 Gaussian 中心到最近像素中心的平均距离。
- `nearest_center_distance_max_540`：最大距离。

---

### 7.2 汇总统计

在 `mean` 或 `summary` 中增加：

```json
{
  "mean": {
    "psnr_direct_sr": 0.0,
    "psnr_corrected_sr": 0.0,
    "gain_db": 0.0,
    "coverage_loss_rate": 0.0,
    "alpha_threshold_loss_rate": 0.0,
    "center_miss_rate": 0.0,
    "subpixel_rate": 0.0,
    "zero_effective_alpha_rate": 0.0,
    "radius_ratio_540_vs_1080": 0.0,
    "alpha_ratio_540_vs_1080": 0.0
  }
}
```

其中：

```text
coverage_loss_rate =
    coverage_loss_count / reference_contributing
```

```text
alpha_threshold_loss_rate =
    alpha_threshold_loss_count / reference_contributing
```

```text
center_miss_rate =
    center_miss_count / total_gaussians
```

```text
subpixel_rate =
    subpixel_count / total_gaussians
```

```text
zero_effective_alpha_rate =
    zero_effective_alpha_count / total_gaussians
```

---

## 8. 如何判断 PSNR 下降的原因

推荐使用下面的判定规则。

### 8.1 如果修正后 PSNR 下降，且 `coverage_loss_rate` 明显升高

结论：

```text
更可能是亚像素 Gaussian 在低分辨率离散采样中丢失。
```

典型特征：

- `coverage_loss_count` 高。
- `alpha_threshold_loss_count` 高。
- `center_miss_count` 高。
- `subpixel_count` 高。
- `zero_effective_alpha_count` 高。
- `radius_ratio_540_vs_1080` 明显小于 1。
- `alpha_ratio_540_vs_1080` 明显小于 1。

这说明协方差可能修正是对的，但低分辨率像素中心太稀疏，导致部分 Gaussian 没有被采到。

---

### 8.2 如果修正后 PSNR 下降，但 `coverage_loss_rate` 没有明显升高

结论：

```text
更可能是协方差修正本身不合适。
```

典型特征：

- `coverage_loss_count` 低。
- `alpha_threshold_loss_count` 低。
- `center_miss_count` 低。
- `subpixel_count` 低。
- `zero_effective_alpha_count` 低。
- 但 `psnr_corrected_sr` 仍低于 `psnr_direct_sr`。
- `radius_ratio_540_vs_1080` 或 `alpha_ratio_540_vs_1080` 偏离预期。

这说明 Gaussian 没有大量丢失，图像差异主要来自协方差或 opacity 修正本身。

---

### 8.3 如果两类指标都异常

结论：

```text
可能同时存在协方差修正误差和离散采样丢失。
```

典型特征：

- `coverage_loss_count` 高。
- `center_miss_count` 高。
- `subpixel_count` 高。
- `psnr_corrected_sr` 低于 `psnr_direct_sr`。
- `radius_ratio_540_vs_1080` 也明显异常。

此时需要进一步做消融实验。

---

## 9. 建议的消融实验

为了进一步区分原因，建议增加两组控制实验。

### 9.1 固定协方差，降低 alpha 阈值

保持：

```text
h_var = 0.075
```

但把 alpha 阈值从：

```text
1 / 255
```

降低到：

```text
1 / 1024
```

或直接设为 0。

如果 PSNR 明显恢复：

```text
更可能是 alpha 阈值导致的 Gaussian 丢失。
```

---

### 9.2 固定 alpha 阈值，恢复协方差

保持 alpha 阈值不变，但把协方差恢复为：

```text
h_var = 0.3
```

如果 PSNR 恢复：

```text
更可能是协方差修正本身不合适。
```

---

### 9.3 同时固定两者

保持：

```text
h_var = 0.3
alpha_threshold = 1/255
```

如果此时 PSNR 最高：

```text
说明当前低分辨率 + 超分协议下，过窄的协方差修正可能不适合该模型。
```

---

## 10. 输出目录

建议使用以下目录：

```text
output/
  low_resolution_super_resolution_validation/
    1080p/
      renders/
      gt/
      gaussian_stats.json
    540p_direct/
      renders/
      gt/
      gaussian_stats.json
    540p_corrected/
      renders/
      gt/
      gaussian_stats.json
    sr_1080p_direct/
      renders/
    sr_1080p_corrected/
      renders/
    psnr_report.json
    psnr_report.csv
    gaussian_loss_report.json
```

其中：

- `1080p/` 保存参考图。
- `540p_direct/` 保存直接低分辨率渲染图。
- `540p_corrected/` 保存修正低分辨率渲染图。
- `sr_1080p_direct/` 保存直接 540p 超分后的图。
- `sr_1080p_corrected/` 保存修正 540p 超分后的图。
- `psnr_report.json` 保存 PSNR 和 Gaussian 统计。
- `gaussian_loss_report.json` 保存更细的 Gaussian 丢失诊断。

---

## 11. 结论

本方案只关注：

```text
540p 渲染 + 超分
```

目标是让修正后的 540p 渲染结果经超分后，比直接 540p 渲染结果更接近 1080p 渲染图像。

低分辨率协方差修正使用：

```text
h_var_540 = 0.3 / 4 = 0.075
```

opacity 修正继续使用当前 `antialiasing` 的 determinant 归一化。

为了判断 PSNR 下降的原因，报告中必须额外统计：

- `coverage_loss_count`
- `alpha_threshold_loss_count`
- `center_miss_count`
- `subpixel_count`
- `zero_effective_alpha_count`
- `radius_ratio_540_vs_1080`
- `alpha_ratio_540_vs_1080`

这些统计可以区分：

```text
协方差修正不合适
还是
亚像素 Gaussian 在低分辨率离散采样中丢失
```
