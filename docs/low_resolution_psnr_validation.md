# 原始 3DGS 低分辨率 PSNR 验证方案

## 1. 验证目标

验证同一份原始 3DGS 模型在低分辨率渲染时，加入协方差修正后是否更接近高分辨率渲染结果。

实验流程：

1. 使用本工程渲染 1080p 图像，作为参考图。
2. 使用同一模型直接渲染 540p 图像。
3. 使用同一模型加入低分辨率修正后，再渲染 540p 图像。
4. 将两张 540p 图像分别 bilinear 拉伸到 1080p。
5. 分别与 1080p 参考图计算 PSNR。
6. 比较直接 540p 与修正 540p 的 PSNR 差值。

本实验不使用：

- `filter_3D`
- fused PLY
- Mip-Splatting 专用格式
- 重新训练

---

## 2. 实验对象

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

推荐先使用 test split，避免训练视角带来的过拟合影响。

---

## 3. 三组渲染

### 3.1 1080p 参考图

使用本工程正常渲染 1080p 图像。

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

---

## 4. 低分辨率修正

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
Sigma_1080_filtered / 4 =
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

因为 1080p 到 540p 是 2 倍降采样。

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

### 4.4 opacity 需要修正，但不是额外手写一层

opacity 需要随 covariance 的变化做能量归一化。当前 rasterizer 的 `antialiasing` 开关已经实现了这件事：

```text
alpha_filtered =
    alpha
    * sqrt(
        det(Sigma)
        / det(Sigma + h_var * I)
      )
```

在本验证中，如果 1080p 参考图启用了 `antialiasing`，则修正 540p 也应启用 `antialiasing`。

由于：

```text
Sigma_1080 = 4 * Sigma_540
```

且：

```text
det(Sigma_1080 + 0.3I)
=
16 * det(Sigma_540 + 0.075I)
```

因此：

```text
sqrt(
    det(Sigma_1080)
    / det(Sigma_1080 + 0.3I)
)
=
sqrt(
    det(Sigma_540)
    / det(Sigma_540 + 0.075I)
)
```

也就是说：

```text
1080p antialiasing 的 opacity 补偿
与
540p 使用 h_var = 0.075 的 antialiasing 补偿
是等价的
```

所以本方案不需要在 `antialiasing` 之外再额外手写一个 opacity 修正因子。

如果 1080p 参考图未启用 `antialiasing`，则 540p 修正渲染也不应启用。此时两边都保持原始 opacity，只比较 covariance 变化。

---

### 4.5 为什么本协议不额外加 1/12

是否加 `1/12` 取决于参考目标是什么。

#### 目标 A：本协议使用的参考

本协议的比较对象是：

```text
1080p 点采样渲染图
```

然后：

```text
540p 渲染图 → bilinear 上采样到 1080p
```

它不是：

```text
1080p 渲染图 → area downsample 到 540p
```

`1/12` 表示一个低分辨率像素的 box footprint 方差，用于模拟“对一个 540p 像素覆盖的面积求平均”。但本协议的 1080p 参考图本身没有做这种低分辨率面积平均。

因此，在这个协议里不应把：

```text
1/12
```

再加到 540p covariance 上。否则会把两件事叠加：

1. 1080p 参考图已有的 `0.3` 像素滤波。
2. 本协议并不存在的 540p 面积平均。

这会导致修正后的 540p 过糊。

#### bilinear 上采样本身也有模糊

需要注意，bilinear 插值不是无模糊操作。它的 tent kernel 在 540p 坐标下每轴方差约为：

```text
Var_bilinear ≈ 1/6
```

如果只按二阶矩匹配 1080p 点采样参考，理论上需要：

```text
h_var_540 =
    0.3 / r² - 1/6
```

对于 `r = 2`：

```text
h_var_540 =
    0.075 - 0.1667
    =
    -0.0917
```

这是负数，无法用正定协方差实现。

因此：

- 一次 540p Gaussian 渲染 + bilinear 上采样，不可能严格等价于 1080p 点采样渲染。
- 本方案中的 `h_var_540 = 0.075` 是让 540p 渲染自身的 Gaussian covariance 对齐 1080p 参考图在 540p 坐标下的 covariance。
- bilinear 带来的额外模糊视为 PSNR 协议的一部分，不再重复建模。

---

### 4.6 如果目标是 area downsample，则应加 1/12

如果参考目标改成：

```text
1080p 渲染 → area downsample → 540p
```

那么就应该加入低分辨率像素 box footprint：

```text
F_box = (1/12) * I
```

此时 540p 的目标 covariance 为：

```text
Sigma_540_area =
    Sigma_540
    + (0.3 / r²) * I
    + (1/12) * I
```

对于 1080p 到 540p：

```text
Sigma_540_area =
    Sigma_540
    + 0.075 * I
    + 0.0833 * I
    =
    Sigma_540
    + 0.1583 * I
```

opacity 也需要根据 1080p 参考是否启用 `antialiasing` 选择公式。

如果 1080p 参考启用了 `antialiasing`：

```text
alpha_540_area =
    alpha
    * sqrt(
        det(Sigma_540)
        / det(Sigma_540 + 0.1583 * I)
      )
```

如果 1080p 参考未启用 `antialiasing`：

```text
alpha_540_area =
    alpha
    * sqrt(
        det(Sigma_540 + 0.075 * I)
        / det(Sigma_540 + 0.1583 * I)
      )
```

原因是：

- 高分辨率端已经把 covariance 从 `Sigma_1080` 变成 `Sigma_1080 + 0.3I`。
- area downsample 又加入低分辨率像素 box。
- opacity 必须按最终 covariance 的行列式比例补偿，才能保持 Gaussian 投影能量。

因此，结论是：

```text
比较 1080p 点采样参考 + bilinear 上采样：
    不加 1/12

比较 1080p 渲染后 area downsample：
    需要 1/12
```

---

## 5. 覆盖概率与像素中心采样的影响

### 5.1 `+0.3` 与 `+0.075` 的连续空间覆盖比例

在连续屏幕坐标下，二者是等比例的。

设：

```text
Sigma_1080 = 4 * Sigma_540
```

并且：

```text
h_var_1080 = 0.3
h_var_540 = 0.3 / 4 = 0.075
```

则：

```text
Sigma_1080 + 0.3I
=
4 * (Sigma_540 + 0.075I)
```

因此滤波后的协方差、特征值、标准差都满足：

```text
sigma_1080 = 2 * sigma_540
```

在以“物理屏幕面积”为单位时，二者的覆盖比例相同。

如果用 3-sigma 半径估算覆盖范围，先分别使用各自的像素坐标单位：

```text
A_1080_in_1080_pixels ∝ pi * (3 * sigma_1080)²
A_540_in_540_pixels   ∝ pi * (3 * sigma_540)²
```

代入：

```text
sigma_1080 = 2 * sigma_540
```

得到：

```text
A_1080_in_1080_pixels =
    4 * A_540_in_540_pixels
```

因此覆盖的像素数量约为 4 倍：

```text
N_pixels_1080 ≈ 4 * N_pixels_540
```

同时，1080p 的单个像素物理面积是 540p 的 `1/4`：

```text
pixel_area_1080 =
    pixel_area_540 / 4
```

所以换算回物理屏幕面积后：

```text
physical_area_1080 =
    N_pixels_1080 * pixel_area_1080
    ≈
    (4 * N_pixels_540)
    * (pixel_area_540 / 4)
    =
    physical_area_540
```

结论是：

```text
覆盖的像素数量：1080p 约为 540p 的 4 倍
覆盖的物理屏幕面积：二者相同
覆盖的图像比例：二者相同
```

### 5.2 离散像素中心导致比例不严格相等

上面的结论只在连续空间或理想化统计下成立。

实际 rasterizer 不是计算连续覆盖面积，而是：

1. 根据 3-sigma 半径确定 tile / pixel 范围。
2. 对每个像素中心计算 Gaussian 响应。
3. 响应低于阈值时丢弃。

当前代码中的半径计算为：

```cpp
float my_radius =
    ceil(3.f * sqrt(max(lambda1, lambda2)));
```

像素中心计算为：

```cpp
float2 pixf = { (float)pix.x, (float)pix.y };
float2 d = { xy.x - pixf.x, xy.y - pixf.y };
```

因此存在离散化误差：

- `ceil` 会引入整数半径差异。
- 540p 像素中心比 1080p 稀疏。
- Gaussian 中心可能落在两个 540p 像素中心之间。
- `alpha < 1/255` 会被跳过。
- 极小 Gaussian 在 540p 下的半径通常会被代码下限推到约 1 个像素，但中心响应可能仍低于阈值。

所以：

```text
+0.3 在 1080p
与
+0.075 在 540p
```

在连续协方差比例上等价，但在离散像素中心采样后的像素覆盖数量不是严格相等。

### 5.3 是否会导致部分 Gaussian 丢失

会。尤其是亚像素 Gaussian。

可能丢失的机制包括：

1. **半径过小**
   ```text
   540p 下的 3-sigma 半径可能不足以覆盖有效像素中心，或投影在图像边界外。
   ```

2. **像素中心距离过远**
   ```text
   Gaussian 中心落在低分辨率像素中心之间。
   ```

3. **中心响应低于 alpha 阈值**
   当前 CUDA 代码会跳过：
   ```text
   alpha < 1 / 255
   ```

4. **tile 范围为空**
   如果：
   ```cpp
   (rect_max.x - rect_min.x)
   * (rect_max.y - rect_min.y)
   == 0
   ```
   预处理会直接 `return`，该 Gaussian 不进入后续排序。

这不是协方差公式错误，而是 3DGS rasterizer 的离散点采样特性：

```text
1080p：更密的像素中心，更容易采到亚像素 Gaussian
540p：更稀疏的像素中心，更容易丢失亚像素 Gaussian
```

### 5.4 对 PSNR 实验的影响

如果某些 Gaussian 在 540p 中丢失，而它们在 1080p 中存在，那么：

```text
540p → bilinear 上采样
```

无法恢复这些 Gaussian 的贡献。

这会导致：

- 低分辨率图像细节减少。
- 小物体或边缘变淡。
- PSNR 可能下降。
- 修正 `h_var` 后仍不能完全消除误差。

因此，PSNR 报告建议额外记录：

- 每个 Gaussian 在 1080p 中的 radius。
- 每个 Gaussian 在 540p 中的 radius。
- 540p 中没有任何像素贡献的 Gaussian 数量。
- 540p 中被 tile 覆盖但 alpha 低于 `1/255` 的数量。
- 1080p 有贡献而 540p 无贡献的 Gaussian 数量。

### 5.5 如何缓解丢失

如果目标是让低分辨率尽量接近高分辨率，可以使用以下方式：

1. **使用 area downsample 协议**
   ```text
   1080p 渲染 → area downsample → 540p
   ```
   这比像素中心采样更稳定。

2. **加入低分辨率 footprint**
   使用：
   ```text
   1/12
   ```
   可以扩大协方差，降低亚像素 Gaussian 丢失概率。

3. **降低 alpha 阈值**
   当前 `1/255` 是硬编码，可改为可配置参数。

4. **使用超采样**
   ```text
   渲染 1080p → 降采样到 540p
   ```
   这是最稳定的方式。

5. **报告 Gaussian 丢失统计**
   在 PSNR 之外检查是否因为离散采样丢失了贡献。

---


## 6. PSNR 比较流程

对每个视角执行：

1. 读取 1080p 参考图 `R_1080`。
2. 读取直接 540p 图 `R_540_direct`。
3. 读取修正 540p 图 `R_540_corrected`。
4. 将两张 540p 图分别 bilinear 上采样到 1080p。
5. 分别计算 PSNR。

伪代码：

```python
up_direct = bilinear_resize(R_540_direct, size=(1080, 1920))
up_corrected = bilinear_resize(R_540_corrected, size=(1080, 1920))

psnr_direct = psnr(up_direct, R_1080)
psnr_corrected = psnr(up_corrected, R_1080)

gain = psnr_corrected - psnr_direct
```

要求：

- 使用同一 bilinear 实现。
- 使用同一 `align_corners` 设置。
- 不做额外裁剪。
- 不做颜色空间转换。
- 不使用 JPEG 压缩，输出 PNG。
- 图像尺寸必须严格一致。

---

## 7. 输出目录

建议使用三个独立目录，避免覆盖：

```text
output/
  low_resolution_validation/
    1080p/
      renders/
      gt/
      gaussian_counts.json
    540p_direct/
      renders/
      gt/
      gaussian_counts.json
    540p_corrected/
      renders/
      gt/
      gaussian_counts.json
    psnr_report.json
    psnr_report.csv
```

`psnr_report.json` 中记录：

```json
{
  "scene": "scene_name",
  "model_path": "model_path",
  "reference_resolution": [1920, 1080],
  "low_resolution": [960, 540],
  "downsample_factor": 2,
  "antialiasing": true,
  "views": [
    {
      "view": "image_name",
      "psnr_direct": 0.0,
      "psnr_corrected": 0.0,
      "gain_db": 0.0
    }
  ],
  "mean": {
    "psnr_direct": 0.0,
    "psnr_corrected": 0.0,
    "gain_db": 0.0
  }
}
```

---

## 8. 命令示例

以下命令假设原图宽度为 1920，高度为 1080。

### 8.1 渲染 1080p

```powershell
python render.py `
  -s D:\path\to\scene `
  -m D:\path\to\model `
  --resolution 1 `
  --skip_train `
  --antialiasing
```

### 8.2 直接渲染 540p

```powershell
python render.py `
  -s D:\path\to\scene `
  -m D:\path\to\model `
  --resolution 2 `
  --skip_train `
  --antialiasing
```

### 8.3 修正渲染 540p

当前工程还没有暴露 `h_var` 参数，因此需要其中一种实现方式：

1. 修改 CUDA rasterizer，把 `h_var` 从常量变成参数。
2. 单独编译一个低分辨率验证版 rasterizer。
3. 在 Python 侧预先调整传入的 covariance。

推荐方式是第 1 种：

```text
h_var_high = 0.3
h_var_low = h_var_high / r²
```

渲染 540p 时传入：

```text
h_var_low = 0.075
```

---

## 9. 验收标准

### 9.1 必须满足

- 1080p 与 540p 使用同一模型文件。
- 1080p 与 540p 使用同一视角列表。
- 540p 图像尺寸严格为 1080p 的一半。
- bilinear 上采样后尺寸严格等于 1080p。
- 三个输出目录互不覆盖。
- 所有图像无 NaN / Inf。
- PSNR 计算使用同一实现。

### 9.2 期望结果

```text
mean_psnr_corrected > mean_psnr_direct
```

即：

```text
mean_gain_db > 0
```

建议同时报告：

- 每个视角的 PSNR。
- 平均 PSNR。
- 最差视角 PSNR。
- PSNR 提升的标准差。
- 提升为正的视角比例。

---

## 10. 结论

本验证方案的核心是：

```text
1080p 渲染参考图
        ↓
直接 540p 渲染
        ↓
修正 540p 渲染
        ↓
分别 bilinear 上采样到 1080p
        ↓
与 1080p 参考图计算 PSNR
```

低分辨率修正的关键不是修改 3D Gaussian，而是把 1080p 渲染中已有的 `0.3` 协方差滤波按坐标比例折算到 540p：

```text
h_var_540 = 0.3 / 4
```

然后保持 `antialiasing` 设置一致。

这样可以验证修正后的 540p 渲染是否比直接 540p 渲染更接近 1080p 参考图。

---
