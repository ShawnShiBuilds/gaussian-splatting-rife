# Counter 低分辨率修正方法对比

## 1. 目的

验证不同低分辨率修正方法对含文字场景的影响，重点观察小文字细节是否丢失。

模型：

```text
D:\AIProject\paper\gaussian-splatting\output\counter_images2_30k
```

数据：

```text
D:\AIProject\paper\gaussian-splatting\data\360_v2\counter
```

输出目录：

```text
output/low_resolution_method_comparison/counter_images2_30k
```

---

## 2. 对比方法

### 2.1 参考图

```text
reference_1080
```

配置：

```text
h_var = 0.3
alpha_threshold = 1/255
coverage_floor = false
```

作为高分辨率参考图。

---

### 2.2 直接 540p

```text
direct_h0.300_alpha1_255
```

配置：

```text
h_var = 0.3
alpha_threshold = 1/255
coverage_floor = false
```

特点：

- 保持原始 3DGS 的固定滤波方差。
- 低分辨率下偏糊。
- 用于观察未修正时的细节表现。

---

### 2.3 修正 540p

```text
corrected_h0.075_alpha1_255
```

配置：

```text
h_var = 0.075
alpha_threshold = 1/255
coverage_floor = false
```

理论：

```text
h_var_low =
    h_var_high / downsample_factor²

0.075 =
    0.3 / 2²
```

特点：

- 540p 坐标下的二阶矩与 1080p 参考图折算到 540p 后一致。
- 整体清晰度应优于直接 540p。
- 但小文字可能仍受亚像素采样影响。

---

### 2.4 降低 alpha 截断阈值

```text
corrected_h0.075_alpha1_1024
```

配置：

```text
h_var = 0.075
alpha_threshold = 1/1024
coverage_floor = false
```

理论：

```text
alpha_threshold: 1/255 -> 1/1024
```

目的：

- 保留原本因像素中心响应低于 `1/255` 而被丢弃的弱 Gaussian。
- 不增加协方差模糊。
- 优先用于恢复小文字这类由弱 Gaussian 叠加形成的细节。

---

### 2.5 Coverage floor

```text
coverage_floor_h0.075_alpha1_1024
```

配置：

```text
h_var = 0.075
alpha_threshold = 1/1024
coverage_floor = true
```

理论：

对每个 Gaussian，近似计算最近像素中心响应：

```text
response ≈ alpha * exp(-d² / (2 * h_var))
```

其中：

```text
d = Gaussian 中心到最近像素中心的距离
```

为了达到 `alpha_threshold`，需要的方差近似为：

```text
h_required =
    d² / (2 * ln(alpha / alpha_threshold))
```

实际使用：

```text
h_effective =
    max(
        0.075,
        min(h_required, 0.3)
    )
```

目的：

- 只对覆盖不足的 Gaussian 增加方差。
- 避免全局加大 `h_var` 导致整体变糊。
- 用于缓解小文字这类亚像素细节丢失。

---

### 2.6 内部 2x2 多采样

```text
internal_2x2_h0.300
```

配置：

```text
先渲染 1080p
再 2x2 average pooling 到 540p
```

理论：

```text
每个 540p 像素由 2x2 个 1080p 子像素平均得到
```

目的：

- 提供低分辨率内部多采样的理论上限。
- 不依赖像素中心是否命中 Gaussian。
- 代价是渲染像素数变为 4 倍。

---

## 3. 输出文件

每个方法目录下包含前 4 个视角：

```text
DSCF5857.JPG
DSCF5858.JPG
DSCF5859.JPG
DSCF5860.JPG
```

目录结构：

```text
output/low_resolution_method_comparison/counter_images2_30k/
  reference_1080/
  direct_h0.300_alpha1_255/
  corrected_h0.075_alpha1_255/
  corrected_h0.075_alpha1_1024/
  coverage_floor_h0.075_alpha1_1024/
  internal_2x2_h0.300/
  comparison_sheets/
```

`comparison_sheets/` 中每个 PNG 为一张 2x3 对比图：

```text
上排：
    reference_1080
    direct_h0.300_alpha1_255
    corrected_h0.075_alpha1_255

下排：
    corrected_h0.075_alpha1_1024
    coverage_floor_h0.075_alpha1_1024
    internal_2x2_h0.300
```

---

## 4. Bilinear 1080p 统一对比目录

所有 540p 方法结果都已使用同一 bilinear 上采样到 1080p：

```text
output/low_resolution_method_comparison/counter_images2_30k/bilinear_1080p_methods
```

目录结构：

```text
bilinear_1080p_methods/
  direct_h0.300_alpha1_255/
  corrected_h0.075_alpha1_255/
  corrected_h0.075_alpha1_1024/
  coverage_floor_h0.075_alpha1_1024/
  internal_2x2_h0.300/
  comparison_sheets/
```

每个方法目录下都是对应视角的 1080p 图像：

```text
00000.png
00001.png
00002.png
00003.png
```

`comparison_sheets/` 中每张图包含：

```text
上排：
    reference_1080
    bilinear_direct_h0.300_alpha1_255
    bilinear_corrected_h0.075_alpha1_255

下排：
    bilinear_corrected_h0.075_alpha1_1024
    bilinear_coverage_floor_h0.075_alpha1_1024
    bilinear_internal_2x2_h0.300
```

Bilinear 参数：

```text
align_corners = False
```

---

## 5. 建议审核顺序

1. 先查看 `comparison_sheets/00000.png`。
2. 对比上排三项，确认修正后的清晰度变化。
3. 再看下排三项，判断小文字是否恢复。
4. 如果需要逐张细看，再打开对应方法目录下的单图。
