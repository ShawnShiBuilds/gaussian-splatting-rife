# 3DGS 结合 VRS 的理论像素数量优化指标设计

## 1. 目标与边界

本方案只设计**理论处理像素数量统计**，不修改训练流程、不修改 3DGS rasterizer、不引入真实 VRS 渲染，也不做画质评测。目标是针对两类策略给出可离线计算、可横向对比的像素数量指标：

1. **逐高斯统一 VRS**：一个投影后的高斯椭圆使用同一个 VRS 档位；档位由投影长短轴、有效透明度、颜色对比共同决定。
2. **高斯内部区域 VRS**：在同一个高斯椭圆内部，按局部透明度变化、颜色对比和方向变化，把中心、边界、尾部设置成不同 VRS 档位。

“像素数量”定义为**等效全分辨率 shading sample 数**，不是实际 GPU 时间。VRS 的 `2x2`、`4x4` 等档位分别把一个区域内的 shading 样本数降为 `1/4`、`1/16`。对 3DGS 来说，这只能表示理论上的 Gaussian 求值样本数；真实的 tile 排序、alpha compositing 和最终像素写出是否减少，取决于后续渲染器重构方式。

## 2. 输入与投影几何

对每个相机视图中的高斯 `g`，输入：

```text
mu_g        3D 均值
Sigma_g     3D 协方差
o_g         sigmoid 后的基础不透明度
c_g         当前视角下的 RGB 颜色
W, J        视图矩阵和投影雅可比
```

3DGS/EWA 投影后的 2D 协方差可写成：

```text
Sigma2D = J W Sigma_g W^T J^T + 0.3 I
```

若启用 antialiasing，还需要把 `opacity * h_convolution_scaling` 作为有效不透明度：

```text
o_eff = o_g * h_convolution_scaling
```

对 `Sigma2D` 做特征分解：

```text
lambda_1 >= lambda_2
sigma_L = sqrt(lambda_1)   长轴标准差
sigma_S = sqrt(lambda_2)   短轴标准差
rho     = sigma_L / sigma_S
```

按 3DGS 的 `3 sigma` 覆盖约定，理论椭圆面积：

```text
A_g = pi * (3 sigma_L) * (3 sigma_S)
     = 9 pi sigma_L sigma_S
```

若考虑图像裁剪和 tile 边界，则应使用实际覆盖像素集合 `P_g`。理论连续版本使用 `A_g`，离散版本使用 `|P_g|`。

## 3. VRS 档位与等效像素成本

采用常见 VRS 档位：

| VRS rate | 样本权重 `w(R)` | 含义 |
|---|---:|---|
| `1x1` | 1 | 每个像素一次 shading |
| `1x2` / `2x1` | 1/2 | 两像素共享一次 shading |
| `2x2` | 1/4 | 四像素共享一次 shading |
| `2x4` / `4x2` | 1/8 | 八像素共享一次 shading |
| `4x4` | 1/16 | 十六像素共享一次 shading |

定义：

```text
w(R) = 1 / (r_x * r_y)
```

### 3.1 基线理论像素数

对单个高斯的连续理论版本：

```text
N_full(g) = A_g
```

对整个视图：

```text
N_full = sum_g A_g
```

离散版本为：

```text
N_full = sum_g |P_g|
```

其中 `P_g` 是该高斯在 `3 sigma` 椭圆内且位于图像内的像素集合。

### 3.2 逐高斯统一 VRS 的像素数

若高斯 `g` 被分配 `R_g = (r_x, r_y)`，连续理论样本数为：

```text
N_uniform(g) = A_g / (r_x * r_y)
```

整个视图：

```text
N_uniform = sum_g A_g / (r_{g,x} * r_{g,y})
```

离散硬件近似：

```text
N_uniform(g) = # { VRS block B : B intersects P_g }
```

如果一个 VRS block 只计算一次 shading sample，则每个相交 block 贡献 `1` 个等效样本。连续公式更适合理论对比，离散公式更接近硬件行为。

### 3.3 高斯内部区域 VRS 的像素数

设高斯内部区域 `k` 使用 `R_k = (r_{k,x}, r_{k,y})`，其面积为 `A_k`，则：

```text
N_region(g) = sum_k A_k / (r_{k,x} * r_{k,y})
```

整个视图：

```text
N_region = sum_g N_region(g)
```

## 4. 高斯内部变化指标

3DGS 的单个高斯在一个相机视图中：

```text
alpha_g(p) = o_eff * exp(-0.5 * (p - mu2D)^T Sigma2D^{-1} (p - mu2D))
```

其中 `p` 是像素中心。当前 3DGS 的每个高斯颜色在同一个视角内是常数，因此**单个高斯内部不存在由 `c_g` 本身造成的空间颜色梯度**。颜色项的作用应定义为：

```text
Delta_c(p) = || c_g - c_ref(p) ||_1 / 3
```

`c_ref(p)` 可以是：

- 背景色；
- 该像素后方已合成颜色；
- 同一 tile 内其他高斯的加权平均颜色；
- 离线估算时的局部参考颜色。

`Delta_c` 越大，说明这个高斯与后方或邻居的颜色差异越大，一旦 alpha 变化被粗采样，重建误差越明显。

### 4.1 方向变化率

沿方向 `s` 的 alpha 梯度：

```text
d alpha_g(p) / ds = alpha_g(p) * (p - mu2D)^T Sigma2D^{-1} s_hat
```

在椭圆主轴坐标系中，令归一化半径为 `q`：

```text
u^2 / sigma_L^2 + v^2 / sigma_S^2 = q^2
```

沿长轴和短轴的变化率可近似为：

```text
D_L(q) = alpha_g(q) * q / sigma_L
D_S(q) = alpha_g(q) * q / sigma_S
```

其中：

```text
alpha_g(q) = o_eff * exp(-q^2 / 2)
```

因此：

```text
D_i(q) = o_eff * q * exp(-q^2 / 2) / sigma_i
```

`i in {L, S}`。

加入颜色对比后的可见变化率：

```text
V_i(q) = D_i(q) * (w_alpha + w_color * Delta_c(q))
```

推荐初始权重：

```text
w_alpha = 1
w_color = 1
```

`V_i(q)` 的单位是“每全分辨率像素的最大可见变化量”。`V_L < V_S`，因此长轴天然更适合粗采样，短轴更适合细采样。

## 5. 方案一：每个高斯统一 VRS

### 5.1 档位选择

对每个高斯先取内部最坏情况：

```text
V_i^max = max_{q in [0, 3]} V_i(q)
```

因为 `q * exp(-q^2 / 2)` 在 `q = 1` 处最大，若 `Delta_c` 常数，则有闭式近似：

```text
V_i^max ~= o_eff * exp(-1/2) * (w_alpha + w_color * Delta_c) / sigma_i
```

给定每像素允许误差 `epsilon`，采样间隔应满足：

```text
r_i * V_i^max <= epsilon
```

因此：

```text
r_i^ideal = epsilon / V_i^max
```

再量化到 VRS 支持的档位：

```text
r_i = clamp(floor(r_i^ideal), 1, 4)
```

最终 `(r_L, r_S)` 需要映射为硬件可用的 `(r_x, r_y)`。

若椭圆主轴接近水平或垂直：

- 长轴接近 `x`：使用 `(r_L, r_S)`；
- 长轴接近 `y`：使用 `(r_S, r_L)`；
- 若需要严格硬件兼容，只允许从 VRS 表中选择合法组合。

若椭圆明显旋转且硬件 VRS 只支持水平/垂直方向，则有两种选择：

1. **保守回退**：使用 `min(r_L, r_S)`，即两个方向都用较细档位；
2. **屏幕块近似**：把多个高斯的局部决策合并到 tile 级 rate mask，然后取 tile 内最保守档位。

理论比较阶段建议同时报告两种结果。

### 5.2 等效像素数

连续理论版本：

```text
N_uniform(g) = 9 pi sigma_L sigma_S / (r_L * r_S)
```

若映射为图像坐标档位：

```text
N_uniform(g) = 9 pi sigma_L sigma_S / (r_x * r_y)
```

### 5.3 特点

优点：

- 计算简单；
- 每个高斯只需一个档位；
- 容易统计每个高斯的压缩率；
- 长短轴自然引入各向异性。

缺点：

- 用内部最坏变化率决定整体档位，中心平坦区域和低透明度尾部也被迫使用较细档位；
- 对可见边界、中心饱和区和尾部无法区分；
- 多个高斯重叠时，硬件 VRS 不能在同一个屏幕区域给不同高斯不同档位，需要额外合并规则。

## 6. 方案二：高斯内部区域 VRS

### 6.1 区域划分

在椭圆主轴坐标系中使用归一化半径 `q` 分环：

```text
0 <= q < q_0        中心区
q_0 <= q < q_1      过渡区
q_1 <= q < q_2      边界高变化区
q_2 <= q <= 3       尾部区
```

推荐初始分环：

```text
q_0 = 0.5
q_1 = 1.0
q_2 = 2.0
```

如果需要捕捉方向差异，可在每个环内继续按角度分扇区，例如 4 或 8 个扇区。理论统计阶段可以先用同心环，后续再加扇区。

每个环的椭圆面积为：

```text
A(q_a, q_b) = pi sigma_L sigma_S * (q_b^2 - q_a^2)
```

因此单个高斯的理论像素数：

```text
N_region(g) = pi sigma_L sigma_S
              * sum_k (q_{k+1}^2 - q_k^2) / (r_{k,L} * r_{k,S})
```

若映射到图像坐标：

```text
N_region(g) = pi sigma_L sigma_S
              * sum_k (q_{k+1}^2 - q_k^2) / (r_{k,x} * r_{k,y})
```

### 6.2 局部档位选择

对每个环 `k` 计算：

```text
V_{k,i} = max_{q in [q_k, q_{k+1}]} V_i(q)
```

然后：

```text
r_{k,i}^ideal = epsilon / V_{k,i}
r_{k,i} = clamp(floor(r_{k,i}^ideal), 1, 4)
```

典型结果：

- 中心 `q < 0.5`：`q` 很小，alpha 梯度接近 0；若后方颜色平坦，可用 `4x4`；
- `q ~= 1`：alpha 变化最大，若透明度和颜色对比高，应使用 `1x1` 或 `2x2`；
- `q >= 2`：alpha 很低，可见贡献小，可使用 `2x4` 或 `4x4`；
- 长轴方向变化率低，可使用较大的 `r`；
- 短轴方向变化率高，应使用较小的 `r`。

如果 `Delta_c(q)` 可从局部合成结果估计，则颜色项也应按区域变化；如果只用高斯属性离线估算，可先用 `Delta_c` 常数或 tile 平均颜色。

### 6.3 连续形式

若把 `r_i(q)` 视为连续函数，则：

```text
N_region(g) = pi sigma_L sigma_S
              * integral_0^3 2q / (r_L(q) * r_S(q)) dq
```

基线：

```text
N_full(g) = pi sigma_L sigma_S * integral_0^3 2q dq
           = 9 pi sigma_L sigma_S
```

这便于推导理论压缩上限。

### 6.4 重叠高斯的合并

如果只做逐高斯理论统计，可以直接相加：

```text
N_region = sum_g N_region(g)
```

如果要模拟真实屏幕 VRS mask，则需要把所有高斯的区域决策投影到固定大小的屏幕 tile，例如 `16x16`。每个 tile 只能有一个档位，推荐使用“最细优先”：

```text
R_tile = argmin_{g overlapping tile} r_{g,x} * r_{g,y}
```

或：

```text
R_tile = finest rate among all Gaussians whose P_g intersects the tile
```

然后：

```text
N_screen_vrs = sum_tile 1 / (r_{tile,x} * r_{tile,y})
```

这个指标与逐高斯样本数不同，应单独输出。它更接近硬件 VRS，但仍不代表 3DGS 当前 rasterizer 的真实耗时。

## 7. 对比实验设计

### 7.1 对比对象

对同一批相机视图计算以下版本：

| 编号 | 方法 | 说明 |
|---|---|---|
| `B0` | 全分辨率基线 | 不使用 VRS，`N_full` |
| `A1` | 仅长短轴 | 只用 `sigma_L / sigma_S` 决定 VRS |
| `A2` | 轴 + 透明度 | 加入 `o_eff` |
| `A3` | 轴 + 透明度 + 颜色 | 加入 `Delta_c` |
| `B1` | 高斯内部分环 | 中心、边界、尾部不同档位 |
| `B2` | 分环 + 方向扇区 | 捕捉旋转椭圆和局部颜色差异 |
| `C1` | 屏幕 tile 合并 | 把 A/B 的决策合并成硬件近似 rate mask |

所有方法使用同一 VRS 档位表和同一误差预算 `epsilon`。

推荐 `epsilon`：

```text
1/255, 2/255, 4/255
```

`1/255` 对应一个 8-bit 灰阶的最小可感知变化，可作为严格设置。

### 7.2 输出指标

每个 view 输出：

```text
view_id
image_width
image_height
gaussian_count
visible_gaussian_count
full_pixel_count
uniform_pixel_count
region_pixel_count
screen_tile_pixel_count
uniform_saving
region_saving
screen_tile_saving
mean_gaussian_compression
median_gaussian_compression
p90_gaussian_compression
fine_area_fraction
coarse_area_fraction
```

其中：

```text
uniform_saving = 1 - N_uniform / N_full
region_saving  = 1 - N_region / N_full
screen_saving  = 1 - N_screen_vrs / N_screen_full
```

每个高斯输出：

```text
gaussian_id
depth
opacity
color_contrast
sigma_L
sigma_S
axis_ratio
ellipse_area
uniform_rate
region_rate_histogram
full_pixel_count
uniform_pixel_count
region_pixel_count
gaussian_compression
```

VRS 档位分布输出：

```text
rate_histogram_1x1
rate_histogram_1x2
rate_histogram_2x1
rate_histogram_2x2
rate_histogram_2x4
rate_histogram_4x2
rate_histogram_4x4
```

### 7.3 统计方式

按以下维度汇总：

1. 每个场景所有 view 的均值；
2. 每个场景的 P50 / P90；
3. 每个高斯按投影面积分桶；
4. 每个高斯按透明度分桶；
5. 每个高斯按颜色对比分桶；
6. 每个像素按重叠高斯数量分桶；
7. 每个屏幕 tile 按最细档位来源分桶。

这可以回答：

- 压缩来自大面积低频高斯还是低透明度高斯；
- 颜色项是否真正改变档位；
- 内部区域 VRS 相比统一 VRS多节省多少；
- 高斯重叠和 tile 合并实际会损失多少理论收益。

## 8. 离线实现方案

### 8.1 输入

从训练好的 `.ply` 读取：

```text
xyz
opacity raw -> sigmoid
scaling raw -> exp
rotation quaternion -> rotation matrix
f_dc / f_rest -> 当前视角颜色
```

从相机文件读取：

```text
world_view_transform
full_proj_transform
width
height
focal_x
focal_y
```

### 8.2 计算流程

伪代码：

```text
for each view:
    load camera matrix
    for each Gaussian:
        project mu to image
        compute Sigma3D
        compute Sigma2D
        eigendecompose Sigma2D
        get sigma_L, sigma_S and orientation

        P_g = pixels inside 3-sigma ellipse and image

        compute o_eff
        compute local or average Delta_c

        if method == uniform:
            compute V_L_max and V_S_max
            choose r_L and r_S
            map to legal VRS rate
            N = area(P_g) / (r_x * r_y)

        else:
            divide ellipse into rings
            for each ring:
                compute V_L(q), V_S(q)
                choose local r_L and r_S
                map to legal VRS rate
                N += ring_area / (r_x * r_y)

        accumulate global statistics

    if hardware_tile_mode:
        project all Gaussian rate regions into screen tiles
        choose finest rate per tile
        accumulate screen VRS pixel count
```

### 8.3 数据输出

建议输出三个文件：

```text
vrs_theory_summary.csv
vrs_theory_per_view.csv
vrs_theory_per_gaussian.csv
```

如果做屏幕 tile 合并，再加：

```text
vrs_theory_per_tile.csv
```

### 8.4 一致性检查

实现后必须检查：

1. `epsilon` 越小，选择档位越细；
2. `w(R)` 单调递减，`4x4` 的权重必须是 `1/16`；
3. `N_region <= N_uniform` 在相同保守阈值下成立；
4. `N_screen_vrs` 不小于按最细高斯单独计算的理想值；
5. 小于一个 VRS tile 的高斯不会在硬件模式下产生内部不同档位；
6. 图像边界裁剪后 `A_g` 与 `|P_g|` 的差异被记录；
7. 所有高斯求和结果与逐 view 汇总一致。

## 9. 与 3DGS 真实开销的关系

本指标只统计理论 shading sample，不等价于当前 3DGS CUDA rasterizer 的实际耗时。当前 3DGS 中：

- tile binning 和排序按高斯 bounding box 进行；
- alpha compositing 逐像素执行；
- 每个像素会处理多个按深度排序的高斯；
- 多个高斯重叠时，不能在同一个像素上分别使用不同 VRS 档位；
- 真正利用 VRS 需要重构渲染路径，例如按 Gaussian 或分层渲染后重建。

因此，本设计输出三类成本：

1. `N_uniform`：逐高斯统一 VRS 的理论样本数；
2. `N_region`：高斯内部区域 VRS 的理论样本数；
3. `N_screen_vrs`：硬件近似屏幕 rate mask 的样本数。

三者不能混为一个“实际加速比”。

## 10. 结论

- **统一 VRS** 适合快速估计每个高斯的理论压缩空间。长短轴给出天然的方向差异，透明度和颜色对比决定可见变化强度。
- **内部区域 VRS** 能区分中心、边界和尾部：中心可粗，边界需细，尾部因低 alpha 可粗。其理论压缩率通常高于统一 VRS。
- **颜色项必须谨慎定义**：3DGS 单个高斯颜色在同一视角内是常数，颜色不能直接产生高斯内部颜色梯度；它应作为与背景或后方合成颜色的对比项，与 alpha 梯度相乘。
- **重叠和 tile 合并会显著影响理论收益**。逐高斯理想压缩率可能很高，但屏幕级 VRS 只能保留一个档位，多个高斯重叠时必须取较细档位。
- 本方案只输出理论像素数量统计，不声称实际渲染加速，也不做质量评价。
