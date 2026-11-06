# 3DGS 逐高斯 VRS 档位选择、像素统计与实际场景测试设计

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

本文不是纯理论推导：第 10 节给出基于当前代码库的实际 rasterizer debug buffer、真实场景、真实相机排序和实际出图 PSNR/SSIM 的落地测试方法。本文不声称理论像素数量直接等于真实 GPU 加速比。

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

## 10. 代码落地与实际场景测试设计

本节将前述指标落到当前 3DGS 代码库中，形成可运行的测试方法。原则是：

- 不修改训练流程；
- 不修改正式 rasterizer 的正确性；
- 不依赖人工构造的理想高斯；
- 使用已训练模型、真实相机和真实 3DGS 排序结果；
- 在 Python 中解析 debug buffers 并模拟逐高斯 VRS；
- 用实际渲染出的 golden 图计算 PSNR/SSIM。

### 10.1 新增脚本

新增：

```text
vrs_rate_benchmark.py
```

脚本依赖当前仓库已有能力：

```python
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel
from diff_gaussian_rasterization import _C
from utils.loss_utils import ssim
```

同时复用或迁移 `analyze_gaussian_pixel_coverage.py` 中已经验证过的内部 buffer 解析函数：

```python
parse_geometry_buffer()
parse_image_ranges()
parse_sorted_point_list()
```

这些函数已经能从 `_C.rasterize_gaussians(..., debug=True)` 返回的 `geomBuffer`、`binningBuffer`、`imgBuffer` 中提取：

```text
radii
means_2d
conic_opacity
tiles_touched
tile ranges
sorted point list
```

因此无需先修改 CUDA 代码即可完成第一版实际测试。

### 10.2 实际数据集与模型

默认测试 Mip-NeRF 360 七个已训练场景：

```text
bicycle_images2_30k
bonsai_images2_30k
counter_images2_30k
garden_images2_30k
kitchen_images2_30k
room_images2_30k
stump_images2_30k
```

约定：

```text
iteration     = 30000
resolution    = images_2
antialiasing  = disabled, 与当前训练配置保持一致
device        = cuda:0
```

相机选择规则：

```python
if scene.test_cameras:
    cameras = scene.getTestCameras()
else:
    cameras = scene.getTrainCameras()
```

如果模型保存的 `cfg_args` 中 `eval=False`，则使用 train cameras，并在报告中明确记录 `split=train`。

推荐分三阶段执行：

| 阶段 | 场景 | 视图数 | 目的 |
|---|---|---:|---|
| smoke | `bicycle` | 1 | 验证 buffer、排序、合成和 golden 一致性 |
| development | `bicycle`, `garden`, `room` | 5 | 调试性能和统计分布 |
| full | 七个场景 | 20 或全部 test views | 出最终对比表 |

### 10.3 模型加载

使用与 `benchmark_super_resolution.py` 相同的加载方式：

```python
dataset.data_device = "cpu"

with torch.inference_mode():
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=iteration,
        shuffle=False,
    )
```

相机均匀采样复用现有逻辑：

```python
def evenly_spaced_indices(total, count):
    if count <= 0 or count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]
```

### 10.4 获取真实 rasterizer 中间数据

第一版直接调用底层接口，而不是只调用 `gaussian_renderer.render()`：

```python
result = _C.rasterize_gaussians(
    background,
    means3D,
    colors_precomp,
    opacities,
    scales,
    rotations,
    scale_modifier,
    cov3D_precomp,
    viewmatrix,
    projmatrix,
    tanfovx,
    tanfovy,
    image_height,
    image_width,
    sh,
    sh_degree,
    camera_position,
    prefiltered,
    antialiasing,
    debug=True,
)
```

返回值包含：

```text
num_rendered
color
radii
geomBuffer
binningBuffer
imgBuffer
invdepths
```

`color` 即当前视图的 `1x1` golden 图。解析内部 buffer 后可以得到真实 tile binning 和深度排序结果：

```python
geometry = parse_geometry_buffer(geom_buffer, gaussian_count)
ranges = parse_image_ranges(img_buffer, pixel_count, tile_count)
point_ids = parse_sorted_point_list(binning_buffer, num_rendered)
```

其中：

```text
ranges[tile_id] = [start, stop)
point_ids[start:stop] = 当前 tile 内按深度排序的高斯 ID
```

这保证测试使用的是真实 3DGS tile 分配、真实高斯顺序和真实投影参数，而不是纯理论重建。

### 10.5 颜色处理

档位选择和质量模拟都必须使用真实视角相关颜色。推荐在 Python 中预计算 `colors_precomp`：

```python
direction = pc.get_xyz - camera.camera_center
direction = direction / direction.norm(dim=1, keepdim=True)
sh_view = pc.get_features.transpose(1, 2).view(
    -1, 3, (pc.max_sh_degree + 1) ** 2
)
rgb = eval_sh(pc.active_sh_degree, sh_view, direction)
colors_precomp = torch.clamp_min(rgb + 0.5, 0.0)
```

这样 `_C.rasterize_gaussians` 的 golden 图和后续 Python 合成都使用同一套颜色，避免颜色来源不一致。

### 10.6 单个 tile 的真实合成流程

3DGS 的 tile 大小为：

```text
BLOCK_X = 16
BLOCK_Y = 16
```

对每个 tile：

1. 从 `ranges` 取出该 tile 的高斯序列；
2. 初始化：

```python
transmittance = torch.ones(tile_height, tile_width)
color = torch.zeros(3, tile_height, tile_width)
```

3. 按排序处理每个高斯；
4. 用 `means_2d` 和 `conic_opacity` 计算真实 alpha：

```python
dx = pixel_x - mean_x
dy = pixel_y - mean_y

power = -0.5 * (conic_xx * dx^2 + conic_yy * dy^2)
          - conic_xy * dx * dy

alpha = opacity_eff * exp(power)
```

5. 计算当前高斯的可见贡献：

```python
F = transmittance * alpha * rgb_g
```

6. 对 `F` 计算相邻像素差：

```python
delta_x = F[:, :, 1:] - F[:, :, :-1]
delta_y = F[:, 1:, :] - F[:, :-1, :]
```

7. 把边缘差异同时归到两个相邻像素，更新该高斯的：

```text
M_x
M_y
M
```

8. 用原始 alpha 更新 golden 合成：

```python
color += transmittance * alpha * rgb_g
transmittance *= 1 - alpha
```

9. 记录该高斯在本 tile 的覆盖像素和 VRS block。

由于 `ranges` 已经是真实 rasterizer 的结果，此流程得到的 `T_g(p)` 来自实际遮挡顺序，而不是假设 `T=1`。

### 10.7 VRS alpha 重建

第一版采用 block 均值规则。对高斯 `g` 的 alpha 矩阵：

```python
alpha_vrs = torch.nn.functional.avg_pool2d(
    alpha.unsqueeze(0),
    kernel_size=(r_y, r_x),
)
alpha_vrs = torch.nn.functional.interpolate(
    alpha_vrs,
    scale_factor=(r_y, r_x),
    mode="nearest",
).squeeze(0)
```

因为 `r_x, r_y in {1, 2, 4}`，且 tile 尺寸为 `16x16`，所以 VRS block 在 tile 内天然对齐。

可选第二档规则为中心采样：

```python
alpha_vrs = alpha[:, ::r_y, ::r_x]
alpha_vrs = torch.nn.functional.interpolate(
    alpha_vrs.unsqueeze(0),
    scale_factor=(r_y, r_x),
    mode="nearest",
).squeeze(0)
```

主结果使用 block 均值，中心采样只作为误差下界。

### 10.8 两遍 tile 合成

实际测试对每个视图执行两遍：

#### Pass 1：golden pass

目的：

- 生成 `I_golden`；
- 获取每个高斯的真实 `T_g(p)`；
- 计算每个高斯的 `M_x`、`M_y`、`M`；
- 统计全分辨率覆盖像素；
- 选择每个高斯的 `R_g`。

#### Pass 2：VRS pass

使用 Pass 1 得到的 `R_g`，重新按同一 tile 和同一排序合成：

```python
color_vrs = 0
transmittance_vrs = 1

for gaussian_id in tile_point_ids:
    alpha = compute_full_alpha(gaussian_id)
    alpha_vrs = reconstruct_alpha(alpha, R_gaussian_id)

    color_vrs += transmittance_vrs * alpha_vrs * rgb_g
    transmittance_vrs *= 1 - alpha_vrs

image_vrs = color_vrs + transmittance_vrs * background
```

两遍都使用真实排序和真实遮挡。Pass 2 中 alpha 重建会改变后续 `T(p)`，这是刻意保留的，因为真实 VRS 渲染也会改变后续合成结果。

### 10.9 实际像素数量统计

理论部分不能只用：

```text
N_vrs = N_full / (r_x * r_y)
```

实际测试应统计屏幕对齐 VRS block：

```text
B_g = { block B : exists p in B, alpha_g(p) >= alpha_threshold }
N_full_actual(g) = |support(P_g)|
N_vrs_actual(g)  = |B_g|
```

推荐：

```text
alpha_threshold = 1 / 255
```

统计时需要注意：

- 同一个高斯可能覆盖多个 16x16 tile；
- `N_vrs_actual(g)` 必须去重 block；
- 不要把多个 tile 的重复 block 直接相加；
- 图像边缘要按实际像素裁剪；
- `N_vrs_actual` 可以大于 `N_full / (r_x * r_y)`，这是正常现象，表示不规则覆盖和 block 对齐带来的损耗。

最终报告同时输出：

```text
analytic_pixel_count
actual_full_pixel_count
actual_vrs_block_count
actual_pixel_saving
```

### 10.10 PSNR/SSIM 计算

复用 `benchmark_super_resolution.py` 的指标实现：

```python
def image_metrics(image, reference):
    image = image.clamp(0.0, 1.0)
    reference = reference.clamp(0.0, 1.0)

    mse = torch.mean((image - reference) ** 2)
    psnr = -10.0 * torch.log10(mse.clamp_min(1.0e-12))
    similarity = ssim(image.unsqueeze(0), reference.unsqueeze(0))

    return {
        "psnr": psnr.item(),
        "ssim": similarity.item(),
    }
```

primary reference：

```text
I_golden = _C.rasterize_gaussians(..., rate = 1x1).color
```

可选 secondary reference：

```text
I_gt = camera.original_image
```

报告中必须区分：

```text
vs_golden = 主要指标，衡量 VRS 引入的退化
vs_gt     = 附加指标，衡量相对真实图像的总误差
```

### 10.11 命令行设计

建议新增参数：

```text
-m, --model_path             已训练模型目录
--iteration                 默认 30000
--num_views                 默认 20，0 表示全部
--split                     auto/test/train，默认 auto
--strategy                  adaptive/fixed_2x2/fixed_4x4/axis_only/opacity_only
--epsilon                   可重复传入，默认 0.01
--alpha_rule                mean/center，默认 mean
--alpha_threshold           默认 1/255
--save_views                默认 3
--output                    默认 model_path/vrs_rate_benchmark
--assert_golden             强制检查 1x1 与 golden 一致
```

smoke 测试：

```powershell
python vrs_rate_benchmark.py `
  -m output/bicycle_images2_30k `
  --iteration 30000 `
  --num_views 1 `
  --strategy adaptive `
  --epsilon 0.01 `
  --save_views 1 `
  --assert_golden
```

完整七场景测试：

```powershell
python vrs_rate_benchmark.py `
  -m output/bicycle_images2_30k `
  --num_views 20 `
  --epsilon 0.004 0.008 0.016 `
  --output benchmark_outputs/vrs_rate_bicycle
```

对七个模型分别运行，或后续增加 `--models` 批量模式。

### 10.12 输出目录

```text
benchmark_outputs/vrs_rate_<scene>/
    results.json
    summary.csv
    per_view.csv
    per_gaussian.csv
    rate_histogram.csv
    previews/
```

`results.json` 记录运行环境：

```text
model_path
source_path
iteration
split
num_available_views
sampled_indices
epsilon list
alpha_rule
alpha_threshold
device
pytorch_version
rasterizer_antialiasing
```

### 10.13 验收标准

第一阶段必须通过：

1. `I_golden` 与 `gaussian_renderer.render()` 的输出一致，PSNR 至少达到数值精度上限；
2. `1x1` 模拟合成与 `I_golden` 的 MSE 小于 `1e-10`；
3. `point_ids` 总数等于 `num_rendered`；
4. 每个 tile 的 `stop - start` 与 `ranges` 一致；
5. 每个 visible Gaussian 只有一个 `R_g`；
6. `M_x` 较大时 `r_x` 不大于 `M_y` 较大时的 `r_y`；
7. `epsilon` 减小时，细档位比例上升，PSNR/SSIM 上升；
8. `fixed_4x4` 的实际 block 数最少，但 PSNR/SSIM 最低；
9. `actual_vrs_block_count` 不使用简单除法结果替代；
10. 输出的 `vs_golden` 与 `vs_gt` 不混在同一列。

### 10.14 实施顺序

建议按以下顺序实现，避免一次性引入过多复杂度：

1. 从 `analyze_gaussian_pixel_coverage.py` 迁移 debug buffer 解析；
2. 在 `vrs_rate_benchmark.py` 中完成模型和相机加载；
3. 实现 golden pass 和 `I_golden` 一致性检查；
4. 实现单 tile 的 alpha、`T_g`、`M_x/M_y` 计算；
5. 实现逐高斯 `R_g` 选择；
6. 实现两遍合成和 VRS alpha 重建；
7. 实现 actual block 像素统计；
8. 实现 PSNR/SSIM 和 CSV/JSON 输出；
9. 先跑 bicycle 单视图；
10. 跑三场景开发集；
11. 跑七场景完整对比。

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

最终质量评测以 `1x1` golden 图为 reference，输出 PSNR 和 SSIM，并与固定档位、几何法、属性法进行对比。测试方法直接使用当前 3DGS 代码库中的已训练模型、真实 tile binning、真实深度排序和真实视角相关颜色，因此结果来自实际场景而非理想化构造。


