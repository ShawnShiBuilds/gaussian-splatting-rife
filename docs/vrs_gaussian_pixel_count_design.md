# 3DGS 逐高斯 VRS 档位选择与理论像素数量评测设计

## 1. 目标与范围

本方案针对 3DGS 设计一套**逐高斯统一的 VRS 档位选择方法**，并给出理论处理像素数量统计与最终出图质量对比方案。

核心思想：

1. 对每个投影后的高斯球，在其覆盖像素内逐像素计算相邻像素间的可见变化。
2. 变化量同时包含：
   - 高斯衰减 `exp(-1/2 d^T Sigma^-1 d)`；
   - 有效 opacity；
   - Gaussian color；
   - 该高斯在当前合成序列中的透射率权重。
3. 对每个高斯取覆盖范围内最大像素间变化。
4. 用该最大变化决定该高斯的唯一 VRS 档位。
5. 使用 `1x1` 档位渲染结果作为 golden reference。
6. 对不同 VRS 策略的最终出图计算 `PSNR` 和 `SSIM`。

本方案分为两部分：

- **理论像素数量统计**：估计每个高斯在不同 VRS 档位下的等效 shading sample 数。
- **离线模拟出图与质量评测**：在不修改正式 rasterizer 的前提下，模拟逐高斯 VRS 对最终图像的影响，并与 `1x1` golden 图比较。

本文不声称理论像素数量直接等于真实 GPU 加速比。

---

## 2. 输入定义

对每个视图中的高斯 `g`，需要以下输入：

```text
mu_g          3D 均值
Sigma3D_g     3D 协方差
o_g           sigmoid 后的基础 opacity
c_g           当前视角下的 RGB 颜色
W, J          视图矩阵与投影雅可比
```

3DGS/EWA 投影后的 2D 协方差：

```text
Sigma2D_g = J W Sigma3D_g W^T J^T + 0.3 I
```

若启用 antialiasing：

```text
o_eff_g = o_g * h_convolution_scaling
```

否则：

```text
o_eff_g = o_g
```

投影中心为 `mu2D_g`。像素 `p` 相对中心的马氏距离为：

```text
d_g(p) = p - mu2D_g
r_g(p) = d_g(p)^T Sigma2D_g^{-1} d_g(p)
```

高斯衰减为：

```text
G_g(p) = exp(-0.5 * r_g(p))
```

单个高斯的 alpha：

```text
alpha_g(p) = o_eff_g * G_g(p)
```

覆盖区域采用 3DGS 的 `3 sigma` 约定：

```text
P_g = { p : r_g(p) <= 9, p inside image }
```

---

## 3. 高斯内逐像素变化指标

### 3.1 单高斯可见贡献

对像素 `p`，高斯 `g` 对最终图像的贡献可写为：

```text
F_g(p) = T_g(p) * alpha_g(p) * c_g
```

其中：

- `alpha_g(p)` 包含 opacity 与高斯衰减；
- `c_g` 是该高斯当前视角下的 RGB 颜色；
- `T_g(p)` 是合成到该高斯前的透射率，即此前所有高斯的累积透过率。

`T_g(p)` 来自 `1x1` golden 渲染过程。引入 `T_g(p)` 的原因是：同一个 alpha 变化如果发生在已经几乎被遮挡的区域，其最终可见变化较小；如果发生在前景透射率高的区域，则最终可见变化较大。

如果只想做单高斯理论统计，可先使用近似：

```text
T_g(p) = 1
```

但最终 PSNR/SSIM 对比方案必须使用 golden pass 中的真实 `T_g(p)`。

### 3.2 相邻像素间变化

对像素 `p`，定义右邻和下邻变化：

```text
Delta_x F_g(p) = || F_g(p + e_x) - F_g(p) ||_1 / 3
Delta_y F_g(p) = || F_g(p + e_y) - F_g(p) ||_1 / 3
```

其中 `e_x = (1, 0)`，`e_y = (0, 1)`。

如果需要更完整地捕捉斜向变化，也可以加入对角邻居：

```text
Delta_d1 F_g(p) = || F_g(p + e_x + e_y) - F_g(p) ||_1 / 3
Delta_d2 F_g(p) = || F_g(p + e_x - e_y) - F_g(p) ||_1 / 3
```

第一版建议只用 `x` 和 `y` 两个方向，因为常见 VRS 档位也是水平/垂直各向异性档位。

对每个像素取局部最大变化：

```text
D_g^x(p) = max(Delta_x F_g(p), Delta_x F_g(p - e_x))
D_g^y(p) = max(Delta_y F_g(p), Delta_y F_g(p - e_y))
```

即一条边的差异同时归到两个相邻像素上，避免漏掉边界像素。

### 3.3 每个高斯的最大像素间变化

对高斯 `g` 的覆盖区域取最大值：

```text
M_g^x = max_{p in P_g} D_g^x(p)
M_g^y = max_{p in P_g} D_g^y(p)
M_g   = max(M_g^x, M_g^y)
```

含义：

- `M_g^x`：水平方向最大像素间变化；
- `M_g^y`：垂直方向最大像素间变化；
- `M_g`：全方向最大像素间变化。

`M_g` 就是该高斯统一 VRS 档位的选择尺度。

### 3.4 与直接梯度的关系

若使用连续梯度近似，则有：

```text
Delta_x F_g(p) ~= || partial F_g / partial x ||_1 / 3
```

但 3DGS 的 alpha 在像素中心采样，且高斯覆盖可能只有几个像素。因此推荐直接计算相邻像素中心差分，而不是使用解析梯度作为主指标。

解析梯度可以作为快速近似或一致性检查：

```text
partial alpha_g / partial p
    = -alpha_g(p) * Sigma2D_g^{-1} d_g(p)
```

---

## 4. 逐高斯统一 VRS 档位选择

### 4.1 VRS 档位

使用以下档位：

| VRS rate | 等效样本数 `w(R)` |
|---|---:|
| `1x1` | 1 |
| `1x2` / `2x1` | 1/2 |
| `2x2` | 1/4 |
| `2x4` / `4x2` | 1/8 |
| `4x4` | 1/16 |

定义：

```text
w(R) = 1 / (r_x * r_y)
```

### 4.2 基于最大像素间变化的快速选择

给定允许的相邻像素可见变化阈值 `epsilon`，先计算理想采样间隔：

```text
s_x = epsilon / M_g^x
s_y = epsilon / M_g^y
```

再量化到合法 VRS 档位：

```text
r_x = clamp(floor(s_x), 1, 4)
r_y = clamp(floor(s_y), 1, 4)
```

即：

```text
R_g = (r_x, r_y)
```

若 `M_g^x` 很小，可以使用较大的水平采样间隔；若 `M_g^y` 很小，可以使用较大的垂直采样间隔。

示例阈值映射：

```text
M <= epsilon / 4   ->  4
epsilon / 4 < M <= epsilon / 2  ->  2
epsilon / 2 < M <= epsilon      ->  1
M > epsilon                   ->  1
```

推荐 `epsilon` 扫描：

```text
epsilon = 1/255, 2/255, 4/255
```

### 4.3 候选档位验证式选择

快速公式可能低估粗档位带来的重建误差。更稳妥的做法是候选档位搜索：

```text
for R in candidates sorted from coarse to fine:
    reconstruct F_g under R
    E_R = max_{p in P_g} || F_R(p) - F_g(p) ||_1 / 3
    if E_R <= epsilon:
        R_g = R
        break
else:
    R_g = (1, 1)
```

推荐优先使用候选验证式选择，快速公式作为初始剪枝或理论分析。

候选档位按粗到细排序：

```text
4x4
2x4 / 4x2
2x2
1x2 / 2x1
1x1
```

各向异性候选需要结合 `M_g^x` 和 `M_g^y` 决定优先顺序。例如：

- 若 `M_g^x < M_g^y`，优先测试 `4x2`；
- 若 `M_g^x > M_g^y`，优先测试 `2x4`。

### 4.4 单高斯统一档位

最终每个高斯只保留一个档位：

```text
R_g = (r_{g,x}, r_{g,y})
```

同一个高斯内部不再分中心、边界、尾部区域。高斯内部逐像素变化只用于计算：

```text
M_g^x, M_g^y, M_g
```

然后取最大值决定该高斯的唯一档位。

---

## 5. 理论像素数量统计

### 5.1 全分辨率基线

对高斯 `g`：

```text
N_full(g) = |P_g|
```

整个视图：

```text
N_full = sum_g |P_g|
```

连续面积版本：

```text
A_g = 9 * pi * sqrt(lambda_1 * lambda_2)
N_full_area = sum_g A_g
```

其中 `lambda_1`、`lambda_2` 是 `Sigma2D_g` 的特征值。

理论对比建议同时输出离散像素数和连续面积数，但以离散像素数为主。

### 5.2 逐高斯 VRS 等效样本数

若高斯 `g` 使用 `R_g = (r_x, r_y)`，等效样本数为：

```text
N_vrs(g) = |P_g| / (r_x * r_y)
```

更接近硬件 block 的版本：

```text
N_vrs_block(g) = # { VRS block B : B intersects P_g }
```

其中 VRS block 大小由 `R_g` 决定。

整个视图：

```text
N_vrs = sum_g N_vrs(g)
```

理论节省率：

```text
saving = 1 - N_vrs / N_full
```

### 5.3 档位分布

每个视图输出 VRS 档位直方图：

```text
count_1x1
count_1x2
count_2x1
count_2x2
count_2x4
count_4x2
count_4x4
```

以及面积加权直方图：

```text
area_fraction_1x1
area_fraction_1x2
area_fraction_2x1
area_fraction_2x2
area_fraction_2x4
area_fraction_4x2
area_fraction_4x4
```

---

## 6. 离线模拟出图方案

### 6.1 golden reference

首先执行标准 `1x1` 渲染：

```text
I_golden = render_3dgs(view, all_gaussians, rate = 1x1)
```

`I_golden` 是所有质量评测的 reference，不使用数据集 GT 图作为 PSNR/SSIM 的 primary reference。

Golden pass 同时记录：

```text
T_g(p)       每个高斯合成前的透射率
alpha_g(p)   全分辨率 alpha
depth_g      高斯深度
R_g          该高斯最终选择的 VRS 档位
```

### 6.2 逐高斯 VRS 模拟

为了不修改正式 CUDA rasterizer，离线模拟在单高斯贡献域上进行。

对高斯 `g`：

1. 在全分辨率像素网格上计算 `alpha_g(p)`。
2. 按 `R_g = (r_x, r_y)` 分 block。
3. 每个 block 内只保留一个 coarse alpha 样本。
4. 将 coarse alpha 重建回全分辨率。
5. 使用重建后的 alpha 参与 alpha compositing。

coarse alpha 的两种可选规则：

#### 规则 A：block 均值

```text
alpha_coarse(B) = mean_{p in B} alpha_g(p)
alpha_vrs(p) = alpha_coarse(B(p))
```

特点：

- 保守，能量更接近原 alpha；
- 更像 box filter；
- 适合作为默认模拟规则。

#### 规则 B：block 中心采样

```text
alpha_coarse(B) = alpha_g(center(B))
alpha_vrs(p) = alpha_coarse(B(p))
```

特点：

- 更接近传统 nearest-sample VRS；
- 误差通常更大；
- 适合作为质量下界测试。

推荐两种都输出，主表使用规则 A。

### 6.3 合成顺序

VRS 模拟仍按原 3DGS 的深度排序执行 alpha compositing：

```text
T = 1
C = 0

for g in sorted_by_depth:
    for p in covered_pixels(g):
        a_vrs = reconstruct(alpha_g, R_g, p)
        C(p) += T(p) * a_vrs(p) * c_g
        T(p) *= 1 - a_vrs(p)

I_vrs = C + T * background
```

需要注意：

- `T_g(p)` 和最终 `T(p)` 在 VRS 模拟中会随 alpha 重建变化；
- 如果完全离线实现成本过高，可先用 golden pass 中的 `T_g(p)` 固定每个高斯的贡献权重，再累加得到近似图像；
- 最终主结果建议使用顺序合成版本，固定 `T_g(p)` 只作为快速近似。

---

## 7. PSNR / SSIM 评测

### 7.1 reference

```text
reference = I_golden(rate = 1x1)
candidate = I_vrs(strategy, epsilon)
```

所有候选图均与同一视图的 `I_golden` 比较。

### 7.2 PSNR

图像像素取 `[0, 1]`：

```text
MSE = mean_{p,c} (I_vrs(p,c) - I_golden(p,c))^2
PSNR = 10 * log10(1 / MSE)
```

如果图像为 8-bit，则：

```text
PSNR = 10 * log10(255^2 / MSE_8bit)
```

推荐统一转换到 `[0, 1]` 后计算。

### 7.3 SSIM

使用标准 SSIM：

```text
SSIM(x, y) = ((2 mu_x mu_y + C1)(2 sigma_xy + C2))
             / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
```

建议配置：

```text
window = 8x8 或 11x11 Gaussian window
data_range = 1
C1 = 0.01^2
C2 = 0.03^2
```

输出整图 SSIM，并可选输出亮度、对比度、结构分量。

### 7.4 聚合方式

每个视图先计算：

```text
psnr_view
ssim_view
```

再输出场景级：

```text
mean_psnr
median_psnr
p10_psnr
mean_ssim
median_ssim
p10_ssim
```

不要先平均图像再算指标。

---

## 8. 对比方法

| 编号 | 方法 | 说明 |
|---|---|---|
| `G` | `1x1` golden | 标准 3DGS 渲染，质量 reference |
| `F1` | 固定 `2x2` | 所有高斯统一使用 `2x2` |
| `F2` | 固定 `4x4` | 所有高斯统一使用 `4x4` |
| `A1` | 最大像素变化 + opacity/衰减 | 使用 `T=1` 的单高斯贡献 |
| `A2` | 最大像素变化 + opacity/衰减/color | 使用 `F_g = alpha_g * c_g` |
| `A3` | golden 透射率加权 | 使用 `F_g = T_g * alpha_g * c_g` |
| `A4` | 候选档位验证 | 用重建误差直接验证选择 |
| `S1` | 仅按长短轴 | 旧几何法，作为消融对照 |
| `S2` | 仅按 opacity | 旧属性法，作为消融对照 |

主对比：

```text
G vs A3
G vs A4
G vs F1
G vs F2
```

消融对比：

```text
A1 vs A2 vs A3
A3 vs A4
A3 vs S1 vs S2
```

---

## 9. 输出文件

建议输出：

```text
vrs_theory_summary.csv
vrs_theory_per_view.csv
vrs_theory_per_gaussian.csv
vrs_quality_per_view.csv
vrs_rate_histogram.csv
```

### 9.1 `vrs_theory_per_view.csv`

```text
view_id
width
height
gaussian_count
visible_gaussian_count
full_pixel_count
vrs_pixel_count
pixel_saving
mean_rate
median_rate
max_rate
psnr
ssim
epsilon
```

### 9.2 `vrs_theory_per_gaussian.csv`

```text
view_id
gaussian_id
depth
opacity_eff
color_l1
projected_area
covered_pixel_count
M_x
M_y
M
R_x
R_y
rate_name
full_pixel_count
vrs_pixel_count
pixel_saving
```

### 9.3 `vrs_quality_per_view.csv`

```text
view_id
strategy
epsilon
reference
psnr
ssim
full_pixel_count
vrs_pixel_count
pixel_saving
```

---

## 10. 实现流程

伪代码：

```text
for each scene:
    load Gaussian model

    for each view:
        render golden image with 1x1

        for each Gaussian g:
            project mean and covariance
            compute P_g
            compute alpha_g(p)
            get T_g(p) from golden pass
            compute F_g(p) = T_g * alpha_g * c_g

            for each p in P_g:
                compute Delta_x F_g(p)
                compute Delta_y F_g(p)

            M_x = max Delta_x
            M_y = max Delta_y

            choose R_g from M_x, M_y and epsilon

            accumulate pixel count statistics

        simulate VRS rendering using R_g for each Gaussian

        compute PSNR(I_vrs, I_golden)
        compute SSIM(I_vrs, I_golden)

    aggregate per-view results
```

---

## 11. 一致性检查

实现后需检查：

1. `epsilon` 变小时，整体档位应变细，PSNR/SSIM 应升高。
2. `1x1` 档位应输出与 golden 完全一致，PSNR 为无穷大或达到数值精度上限。
3. 固定 `4x4` 通常理论像素节省最多，但 PSNR/SSIM 最低。
4. 候选验证式 `A4` 不应比 `A3` 差，除非候选搜索实现有误。
5. `M_x` 大时 `r_x` 不应大于 `M_y` 对应的 `r_y`。
6. 每个高斯只允许一个 `R_g`，不能出现同一高斯内部多个档位。
7. PSNR/SSIM 的 reference 必须是同视图 `1x1` golden，而不是数据集 GT。
8. 理论像素节省率和 PSNR/SSIM 必须分开汇报，不能合并成单一加速比。

---

## 12. 结论

本设计将 VRS 档位选择从几何近似改为**基于最终可见贡献的逐像素变化**：

```text
F_g(p) = T_g(p) * alpha_g(p) * c_g
```

其中：

- `T_g(p)` 引入遮挡与合成顺序；
- `alpha_g(p)` 同时包含 opacity 和 Gaussian falloff；
- `c_g` 使最终变化按颜色通道加权。

每个高斯在其覆盖像素内计算相邻像素间的最大变化，并用该最大值选择唯一 VRS 档位。这样可以保证：

- 变化平坦的高斯使用粗档位；
- 边界或高对比区域自动回退到细档位；
- 每个高斯内部只有一个档位，便于统计和模拟。

最终质量评测以 `1x1` golden 图为 reference，输出 PSNR 和 SSIM，并与固定档位、几何法、属性法进行对比。
