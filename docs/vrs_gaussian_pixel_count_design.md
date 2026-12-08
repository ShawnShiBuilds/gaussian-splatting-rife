# 3DGS 逐高斯 VRS 档位选择、像素统计与实际场景测试设计

## 1. 目标与范围

本方案针对 3DGS 设计一套**逐高斯统一的 VRS 档位选择方法**，并给出理论处理像素数量统计与最终出图质量对比方案。

核心思想：

1. 对每个投影后的高斯球，在其覆盖像素内逐像素计算相邻像素间的变化。
2. 变化量由确定性量直接计算：
   - 高斯衰减 `exp(-1/2 d^T Sigma^-1 d)`；
   - 有效 opacity；
   - 当前视角下的 Gaussian color。
3. 第一版不引入透射率权重 `T_g(p)`；每个像素可以直接计算得到自己需要的 VRS 档位。
4. 为满足“每个高斯使用同一个 VRS 档位”的约束，把像素级档位聚合成该高斯的统一档位。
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

### 3.1 单高斯确定性贡献

对像素 `p`，高斯 `g` 的单高斯贡献定义为：

```text
F_g(p) = alpha_g(p) * c_g
```

其中：

```text
alpha_g(p) = o_eff_g * exp(-0.5 * r_g(p))
F_g(p) in R^3
```

- `alpha_g(p)` 同时包含有效 opacity 和 Gaussian falloff；
- `c_g` 是该高斯当前视角下的 RGB 颜色；
- 投影中心、`Sigma2D_g`、`o_eff_g` 和 `c_g` 在给定视图中都是确定的。

因此不需要先渲染 golden 图、不需要读取每个高斯的透射率，也不需要知道遮挡顺序，就可以直接计算：

```text
F_g(p), F_g(p + e_x), F_g(p + e_y)
```

透射率加权版本：

```text
T_g(p) * alpha_g(p) * c_g
```

不作为第一版主方案。它可以作为后续可选消融，用于分析遮挡对最终可见误差的影响。

### 3.2 相邻像素间变化

对像素 `p`，定义右邻和下邻变化：

```text
Delta_x F_g(p) = || F_g(p + e_x) - F_g(p) ||_1 / 3
Delta_y F_g(p) = || F_g(p + e_y) - F_g(p) ||_1 / 3
```

其中 `e_x = (1, 0)`，`e_y = (0, 1)`。

由于 `c_g` 在同一个高斯内是常数，上式等价于：

```text
Delta_x F_g(p)
= |alpha_g(p + e_x) - alpha_g(p)| * ||c_g||_1 / 3

Delta_y F_g(p)
= |alpha_g(p + e_y) - alpha_g(p)| * ||c_g||_1 / 3
```

这说明 color 的作用是把 alpha 的空间变化转换成可见 RGB 变化。若 `c_g` 很小，同一个 alpha 变化对应的可见变化也小；若 `c_g` 与背景或后续合成颜色差异大，则该变化对最终图像更明显。

如果需要更完整地捕捉斜向变化，也可以加入对角邻居。第一版建议只用 `x` 和 `y` 两个方向，因为常见 VRS 档位也是水平/垂直各向异性档位。

一条边上的差异同时归到两个相邻像素：

```text
D_g^x(p) = max(Delta_x F_g(p), Delta_x F_g(p - e_x))
D_g^y(p) = max(Delta_y F_g(p), Delta_y F_g(p - e_y))
```

### 3.3 逐像素直接计算 VRS 档位

给定允许的相邻像素可见变化阈值 `epsilon`，像素 `p` 可以直接计算自己的理想档位：

```text
r_p,x^ideal = epsilon / D_g^x(p)
r_p,y^ideal = epsilon / D_g^y(p)
```

量化到合法 VRS 采样间隔：

```text
r_p,x = clamp(floor(r_p,x^ideal), 1, 4)
r_p,y = clamp(floor(r_p,y^ideal), 1, 4)
R_p   = (r_p,x, r_p,y)
```

推荐阈值映射：

```text
D <= epsilon / 4   ->  4
epsilon / 4 < D <= epsilon / 2  ->  2
D > epsilon / 2    ->  1
```

推荐 `epsilon` 扫描：

```text
epsilon = 1/255, 2/255, 4/255
```

逐像素档位 `R_p` 是完整的高斯内变化指标。它表示：如果不受“每个高斯一个档位”约束，像素 `p` 及其相邻边在这个高斯内需要什么采样密度。`R_p` 是单高斯诊断量，不是最终屏幕 VRS mask；第一版最终仍会聚合为每个高斯的 `R_g`。

### 3.4 聚合为每个高斯的统一档位

为了满足每个高斯只有一个 VRS 档位，对像素级档位取最细要求：

```text
r_{g,x} = min_{p in P_g} r_p,x
r_{g,y} = min_{p in P_g} r_p,y
R_g     = (r_{g,x}, r_{g,y})
```

注意这里取 `min` 而不是 `max`，因为较大的 `r` 表示较粗采样；任何像素需要细采样时，整个高斯都必须回退到细档位。

同时记录最大像素间变化：

```text
M_g^x = max_{p in P_g} D_g^x(p)
M_g^y = max_{p in P_g} D_g^y(p)
M_g   = max(M_g^x, M_g^y)
```

在阈值映射下，`min r_p` 与由 `M_g` 推导出的保守档位等价：

```text
R_g = rate_from_max_change(M_g^x, M_g^y, epsilon)
```

因此可以直接逐像素计算 `R_p`，也可以先计算 `M_x/M_y` 再推导 `R_g`。推荐实现中同时保存：

```text
M_x, M_y, M
per-pixel rate histogram
final uniform R_g
```

这样既能解释高斯内部的中心/边界/尾部变化，又保证最终每个高斯只有一个档位。

### 3.5 与直接梯度的关系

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

### 4.2 逐像素直接档位

第一版主策略不使用透射率，也不先取最大值。流程为：

```text
for p in P_g:
    compute alpha_g(p)
    compute D_g^x(p), D_g^y(p)
    compute R_p = (r_p,x, r_p,y)
```

然后按方向取最细要求：

```text
r_{g,x} = min_{p in P_g} r_p,x
r_{g,y} = min_{p in P_g} r_p,y
R_g     = (r_{g,x}, r_{g,y})
```

这等价于用最大像素间变化做保守选择，但实现语义更直接：先知道每个像素需要什么档位，再为整个高斯选择能覆盖所有像素要求的唯一档位。

### 4.3 最大变化的等价形式

若只需要最终统一档位，可以先计算：

```text
M_g^x = max_{p in P_g} D_g^x(p)
M_g^y = max_{p in P_g} D_g^y(p)
```

再计算：

```text
s_x = epsilon / M_g^x
s_y = epsilon / M_g^y

r_{g,x} = clamp(floor(s_x), 1, 4)
r_{g,y} = clamp(floor(s_y), 1, 4)
```

该结果与逐像素 `min r_p` 聚合一致，适合作为快速实现或交叉验证。

### 4.4 候选档位验证

阈值公式可能低估粗档位带来的重建误差。可选的验证式选择为：

```text
for R in candidates sorted from coarse to fine:
    reconstruct alpha_g under R
    E_R = max_{p in P_g} || F_R(p) - F_g(p) ||_1 / 3
    if E_R <= epsilon:
        R_g = R
        break
else:
    R_g = (1, 1)
```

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

主结果可以先使用逐像素直接档位；候选验证作为更保守的对照方法。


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

Golden pass 输出：

```text
I_golden
alpha_g(p)   全分辨率 alpha
depth_g      高斯深度
R_g          该高斯最终选择的 VRS 档位
```

档位选择不记录、也不依赖每个高斯的 `T_g(p)`。排序和合成只用于生成 golden 图与后续 VRS 模拟图。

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

- VRS 模拟中的 `T(p)` 会随 alpha 重建变化；
- 第一版不需要预先保存每个高斯的 `T_g(p)`；
- 主结果使用顺序合成版本，保证遮挡顺序与最终图像一致。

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
| `A1` | 逐像素变化 + opacity/衰减 | 只使用 alpha 变化 |
| `A2` | 逐像素变化 + opacity/衰减/color | 主方案，`F_g = alpha_g * c_g` |
| `A3` | 透射率加权 | 可选后续消融，`F_g = T_g * alpha_g * c_g` |
| `A4` | 候选档位验证 | 用重建误差直接验证选择 |
| `S1` | 仅按长短轴 | 旧几何法，作为消融对照 |
| `S2` | 仅按 opacity | 旧属性法，作为消融对照 |

主对比：

```text
G vs A2
G vs A4
G vs F1
G vs F2
```

消融对比：

```text
A1 vs A2
A2 vs A4
A2 vs S1 vs S2
```

`A3` 只作为后续可选消融，不进入第一版主表。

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
pixel_rate_histogram_json
pixel_rate_1x1_fraction
pixel_rate_1x2_fraction
pixel_rate_2x1_fraction
pixel_rate_2x2_fraction
pixel_rate_2x4_fraction
pixel_rate_4x2_fraction
pixel_rate_4x4_fraction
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

5. 计算当前高斯的确定性贡献用于档位选择：

```python
F = alpha * rgb_g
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

9. 记录该高斯在本 tile 的覆盖像素、逐像素档位直方图和 VRS block。

这里的 `transmittance` 只用于复现 golden 图，不参与 `F = alpha * rgb_g` 的档位选择。由于 `ranges` 来自真实 rasterizer，排序和遮挡顺序仍然是实际场景结果。

### 10.7 VRS alpha 重建

> 当前实现已从屏幕对齐 VRS block 改为**图元粒度**：uniform 方案的粗采样网格锚定在每个高斯自己的投影中心，不再有屏幕 block 对齐与截断，见 10.7.1。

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

#### 10.7.1 图元粒度重建（当前 uniform 方案实现）

本测试不追求像素数量的实际优化：alpha 仍可全量逐像素计算。模拟的是**硬件 VRS 的 FS 线程模型**——若硬件支持逐图元 shading rate，一个 `r_x * r_y` 块内只需一次 shading 求值，结果广播到块内所有像素，统计时计 1 个 FS 线程。

屏幕对齐 block 有两个问题：不规则覆盖导致 block 数膨胀（截断损耗），且相邻高斯被强行对齐到同一网格。当前实现以图元（高斯）为粒度：

```text
phase_x = round(mu2D_g.x) mod r_x
phase_y = round(mu2D_g.y) mod r_y
```

对高斯 `g`，粗采样网格锚定在其投影中心：块边界为
`x ≡ round(mu2D_g.x) (mod r_x)`、`y ≡ round(mu2D_g.y) (mod r_y)`。

```python
reconstructed = reconstruct_vrs_alpha_primitive(
    alpha_g, r_x, r_y, phase_x, phase_y
)
```

每个块只做**一次求值**：取块锚点像素（块左上角像素，裁剪到图像内）的 alpha，广播到块内全部像素。这与硬件 VRS 的语义一致（一个 fragment shader invocation 覆盖 `r_x * r_y` 个像素），因此：

- 合成中的颜色累计 `T(p) * alpha_vrs(p) * c_g` 对块内像素使用同一个求值结果；
- FS 线程数 = 覆盖块数，`vrs_sample_count(g) = |P_g| / (r_x * r_y)`（解析值，无屏幕对齐损耗）。

注意单点求值不保证 alpha 能量守恒（块内非中心像素的值被锚点值替代），这正是硬件 VRS 的真实行为，质量差异由 PSNR/SSIM 相对 golden 图度量。

### 10.8 两遍 tile 合成

实际测试对每个视图执行两遍：

#### Pass 1：golden pass

目的：

- 生成 `I_golden`；
- 基于确定性 `F_g = alpha_g * c_g` 计算逐像素变化和逐像素档位；
- 聚合得到每个高斯的 `R_g`；
- 记录 `M_x`、`M_y`、`M`；
- 统计全分辨率覆盖像素。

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

> 历史版本按屏幕对齐 VRS block 统计。当前实现已改为**图元粒度**统计，不做 block 级截断，见 10.9.1。

历史版本统计屏幕对齐 VRS block：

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

#### 10.9.1 图元粒度统计（当前实现）

屏幕对齐 block 统计把不规则覆盖与网格对齐的损耗计入样本数，掩盖了 VRS 档位本身的效果。当前实现以图元（高斯）为粒度直接解析计算：

```text
full_pixel_count(g)  = |P_g|
vrs_sample_count(g)  = |P_g| / (r_x * r_y)
```

其中 `R_g = (r_x, r_y)` 是高斯 `g` 的统一档位。粗采样网格锚定在高斯自己的投影中心（见 10.7.1），因此不存在屏幕 block 对齐带来的额外样本，`vrs_sample_count` 是精确的解析值而非 block 计数。

最终报告输出：

```text
analytic_pixel_count      = sum_g |P_g| / (r_x * r_y)
actual_full_pixel_count   = sum_g |P_g|
actual_pixel_saving       = 1 - analytic_pixel_count / actual_full_pixel_count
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
8. `fixed_4x4` 的理论样本数最少，但 PSNR/SSIM 最低；
9. uniform 方案的 `vrs_sample_count` 为图元粒度解析值 `|P_g| / (r_x * r_y)`，重建网格锚定在高斯投影中心；
10. 输出的 `vs_golden` 与 `vs_gt` 不混在同一列。

### 10.14 实施顺序

建议按以下顺序实现，避免一次性引入过多复杂度：

1. 从 `analyze_gaussian_pixel_coverage.py` 迁移 debug buffer 解析；
2. 在 `vrs_rate_benchmark.py` 中完成模型和相机加载；
3. 实现 golden pass 和 `I_golden` 一致性检查；
4. 实现单 tile 的 alpha、`F_g = alpha_g * c_g`、逐像素档位和 `M_x/M_y` 计算；
5. 实现逐高斯 `R_g` 选择；
6. 实现两遍合成和 VRS alpha 重建；
7. 实现 actual block 像素统计；
8. 实现 PSNR/SSIM 和 CSV/JSON 输出；
9. 先跑 bicycle 单视图；
10. 跑三场景开发集；
11. 跑七场景完整对比。

### 10.15 已实现验证结果

> 本节保留初始单方案验证；最新统一 VRS 与高斯内部逐像素 VRS 的双方案实现和 Garden 对比见第 13 节。

当前实现已落地为：

```text
vrs_rate_benchmark.py
tests/test_vrs_rate_benchmark.py
```

实现要点：

- 直接调用本地 `submodules/diff-gaussian-rasterization` 的 debug rasterizer；
- 解析真实 `geomBuffer`、`binningBuffer` 和 `imgBuffer`；
- 使用真实 tile binning 和深度排序；
- 逐像素计算确定性变化并聚合为每个高斯的唯一 VRS 档位；
- 使用 block 均值模拟 VRS alpha；
- 用真实 `1x1` golden 图计算 PSNR/SSIM；
- 输出理论像素数量、实际 VRS block 数和逐高统计。

#### 单一高斯验证

配置：

```text
image     = 128 x 128
epsilon   = 0.05
opacity   = 0.85
scale     = (0.42, 0.26, 0.18)
color     = (0.15, 0.75, 0.35)
```

结果：

```text
golden_python_mse = 9.72e-18
full_pixel_count  = 4960
vrs_sample_count  = 1280
pixel_saving      = 74.19%
PSNR              = 50.386
SSIM              = 0.996633
```

该结果满足：

- Python 合成与 CUDA golden 完全一致；
- 单高斯内部确实存在逐像素档位差异；
- 聚合后的统一档位带来明显像素节省；
- VRS 模拟图与 golden 图仍保持高相似度。

#### Garden 实际模型验证

模型：

```text
D:/AIProject/paper/gaussian-splatting/output/garden_images2_30k
```

配置：

```text
iteration = 30000
view      = 92
epsilon   = 0.05
split     = auto
```

结果：

```text
golden_python_mse = 9.614e-13
pixel_saving      = 58.1091%
PSNR              = 31.598
SSIM              = 0.960930
```

该结果表明：

- 在真实 3DGS 模型上，Python 合成仍能精确复现 CUDA golden；
- 真实场景中逐高斯统一 VRS 可带来约 `58%` 的理论 shading sample 节省；
- 在 `epsilon=0.05` 下，最终图像相对 golden 仍保持 `31.6 dB` PSNR 和 `0.961` SSIM。

---
## 11. 一致性检查

实现后需检查：

1. `epsilon` 变小时，整体档位应变细，PSNR/SSIM 应升高。
2. `1x1` 档位应输出与 golden 完全一致，PSNR 为无穷大或达到数值精度上限。
3. 固定 `4x4` 通常理论像素节省最多，但 PSNR/SSIM 最低。
4. 候选验证式 `A4` 不应比直接阈值式 `A2` 差，除非候选搜索实现有误。
5. `M_x` 大时 `r_x` 不应大于 `M_y` 对应的 `r_y`。
6. 每个高斯只允许一个 `R_g`，不能出现同一高斯内部多个档位。
7. PSNR/SSIM 的 reference 必须是同视图 `1x1` golden，而不是数据集 GT。
8. 理论像素节省率和 PSNR/SSIM 必须分开汇报，不能合并成单一加速比。

---

## 12. 结论

本设计将 VRS 档位选择从几何近似改为**基于单高斯确定性贡献的逐像素变化**：

```text
F_g(p) = alpha_g(p) * c_g
```

其中：

- `alpha_g(p)` 同时包含 opacity 和 Gaussian falloff；
- `c_g` 使 alpha 的空间变化按颜色通道加权；
- 给定视角后，高斯投影、opacity 和 color 都是确定量。

每个高斯在其覆盖像素内先直接计算逐像素变化和逐像素 VRS 档位，再取最细要求聚合成唯一 VRS 档位。这样可以保证：

- 变化平坦的高斯使用粗档位；
- 中心、边界、尾部的要求可以直接从像素级指标解释；
- 边界或高对比区域自动回退到细档位；
- 每个高斯内部只有一个档位，便于统计和模拟。

第一版档位选择不依赖透射率，因此不需要两遍依赖遮挡的权重计算；透射率只出现在最终合成中。最终质量评测以 `1x1` golden 图为 reference，输出 PSNR 和 SSIM，并与固定档位、几何法、属性法进行对比。测试方法直接使用当前 3DGS 代码库中的已训练模型、真实 tile binning、真实深度排序和真实视角相关颜色，因此结果来自实际场景而非理想化构造。

---

## 13. 统一 VRS 与高斯内部逐像素 VRS 的实现与差异

### 13.1 共同基础

对每个高斯球，先投影到屏幕空间：

```text
Sigma2D = J W Sigma3D W^T J^T + 0.3 I
```

对像素 `p`：

```text
d = p - mu2D
alpha(p) = o_eff * exp(-0.5 * d^T Sigma2D^-1 d)
F(p) = alpha(p) * c_g
```

相邻像素变化为：

```text
Delta_x F(p) = ||F(p + e_x) - F(p)||_1 / 3
Delta_y F(p) = ||F(p + e_y) - F(p)||_1 / 3
```

因为 `c_g` 在同一个高斯内是常数，所以：

```text
Delta_x F(p)
= |alpha(p + e_x) - alpha(p)| * ||c_g||_1 / 3
```

因此：

- opacity 越高，同样的 alpha 空间变化越可见；
- color 幅度越大，同样 alpha 变化造成的 RGB 变化越大；
- 短轴方向变化更快，需要更细采样；
- 长轴方向变化更慢，可以用更粗采样。

给定阈值 `epsilon`，档位映射为：

```text
D <= epsilon / 4   ->  4
epsilon / 4 < D <= epsilon / 2  ->  2
D > epsilon / 2    ->  1
```

### 13.2 方案一：每个高斯统一 VRS

实现流程：

1. 投影高斯，得到 `mu2D`、`Sigma2D`、`o_eff`、`c_g`；
2. 计算 alpha 覆盖区域 `P_g`；
3. 逐像素计算 `D_x(p)`、`D_y(p)`；
4. 对整个高斯取最大值：

```text
M_x = max_{p in P_g} D_x(p)
M_y = max_{p in P_g} D_y(p)
```

5. 用最大值选择唯一档位：

```text
R_g = (quantize(epsilon / M_x), quantize(epsilon / M_y))
```

像素统计：

```text
N_vrs(g) = |P_g| / (r_x * r_y)
```

或使用实际 VRS block 数：

```text
N_vrs_actual(g) = |B_g|
```

特点：

- 实现简单；
- 每个高斯只有一个档位；
- 保守，由最坏像素决定整体档位；
- 中心平坦区域和低 alpha 尾部也被迫使用边界需要的细档位；
- 理论像素节省率低于逐像素方案。

### 13.3 方案二：高斯内部逐像素 VRS

实现流程：

1. 同样投影高斯；
2. 计算 alpha 覆盖区域；
3. 逐像素计算 `D_x(p)`、`D_y(p)`；
4. 不取最大值，直接为每个像素计算：

```text
r_x(p) = quantize(epsilon / D_x(p))
r_y(p) = quantize(epsilon / D_y(p))
R_p = (r_x(p), r_y(p))
```

5. 得到高斯内部 rate map；
6. 渲染时按像素所在档位对 alpha 做局部降采样和重建；
7. 统计理论样本数：

```text
N_vrs(g) = sum_{p in P_g} 1 / (r_x(p) * r_y(p))
```

特点：

- 中心、边界、尾部可以分别处理；
- 长轴方向更容易粗采样；
- 短轴方向自动细采样；
- 相同质量下通常像素节省更多；
- 相同像素预算下质量更好；
- 实现和调度复杂；
- 与当前 3DGS rasterizer 不直接兼容；
- 多个高斯重叠时，同一屏幕像素不能同时属于多个不同 VRS 档位。

### 13.4 两者的差异

| 维度 | 每个高斯统一 VRS | 高斯内部逐像素 VRS |
|---|---|---|
| 决策粒度 | 一个高斯一个档位 | 一个像素一个档位 |
| 使用的变化量 | 覆盖区域内最大变化 `M_x/M_y` | 每个像素自己的 `D_x(p)/D_y(p)` |
| 档位结果 | `R_g = (r_x, r_y)` | `R_p = (r_x(p), r_y(p))` |
| 保守程度 | 很保守 | 更精细 |
| 中心区域 | 被迫使用边界要求的细档位 | 中心可以使用粗档位 |
| 边界区域 | 决定整个高斯的档位 | 只在边界使用细档位 |
| 尾部区域 | 被迫使用统一档位 | 尾部可单独用粗档位 |
| 长短轴 | 通过 `M_x/M_y` 体现 | 通过每个像素局部变化体现 |
| 像素节省 | 较低 | 较高 |
| 质量控制 | 简单、稳定 | 更精确，但实现复杂 |
| 与当前 3DGS 兼容性 | 较高 | 较低 |
| 统计难度 | 简单 | 复杂 |
| 实际渲染难度 | 较低 | 高 |

### 13.5 逐像素档位如何聚合成统一档位

如果最终约束是“每个高斯只能用一个 VRS 档位”，则逐像素档位需要聚合：

```text
r_{g,x} = min_{p in P_g} r_x(p)
r_{g,y} = min_{p in P_g} r_y(p)
```

这里取 `min`，因为：

- `r` 越大，采样越粗；
- 任何一个像素需要细采样，整个高斯都必须回退到细档位。

这等价于：

```text
R_g = rate_from_max_change(M_x, M_y, epsilon)
```

因此：

- 逐像素档位是诊断量；
- 统一档位是聚合后的最终量；
- 如果只允许一个高斯一个档位，逐像素方案最终会退化为保守的统一方案。

### 13.6 当前实现中的对应关系

`vrs_rate_benchmark.py` 同时实现两种渲染方案：

```text
--scheme uniform   每个高斯统一 VRS
--scheme interior  高斯内部逐像素 VRS
--scheme both      同时输出两种方案
```

两种方案共用同一批真实 rasterizer 中间数据：

```text
means_2d
conic_opacity
tile ranges
sorted point list
```

统计输出包括：

```text
full_pixel_count
raw_vrs_sample_count
raw_pixel_saving
raw_psnr
raw_ssim
quality_guard_applied
vrs_sample_count
pixel_saving
psnr
ssim
```

其中：

- `raw_*` 表示未启用质量守卫时的理论 VRS 结果；
- 非 `raw_*` 字段表示最终采用的结果；
- 如果 `raw_psnr < min_psnr`，质量守卫会把该方案回退到 `1x1`，保证最终 `PSNR >= min_psnr`。

### 13.7 Garden 对比结果

模型：

```text
D:/AIProject/paper/gaussian-splatting/output/garden_images2_30k
```

配置：

```text
view             = 92
iteration        = 30000
epsilon          = 0.02
vrs_alpha_limit  = 0.02
min_psnr         = 40
scheme           = both
```

结果：

| Scheme | Raw saving | Raw PSNR | Final saving | Final PSNR | Guard |
|---|---:|---:|---:|---:|---|
| `uniform` | `1.4239%` | `48.915 dB` | `1.4239%` | `48.915 dB` | off |
| `interior` | `34.1763%` | `30.572 dB` | `0.0000%` | `120.000 dB` | on |

解释：

- `uniform` 在该配置下已经满足 `PSNR > 40`，因此保留 VRS；
- `interior` 的理论像素节省更高，但直接渲染的 PSNR 低于 40；
- 质量守卫触发后，`interior` 回退到 `1x1`，最终 PSNR 达到数值上限；
- raw 结果保留用于展示理论像素收益，final 结果用于满足质量约束；
- 这说明逐像素方案的理论收益更高，但在真实场景的重叠合成中更容易引入可见误差。

---

## 14. 基于长短轴/opacity/color 的单高斯统一 VRS 公式

### 14.1 公式

对高斯 `g`，从 `conic_opacity` 可以直接得到 2D 逆协方差 `Q`：

```text
Q = (qxx, qxy, qyy)
```

对应协方差：

```text
Sigma_xx = qyy / det(Q)
Sigma_yy = qxx / det(Q)
det(Q)   = qxx * qyy - qxy^2
```

屏幕方向标准差：

```text
sigma_x = sqrt(Sigma_xx)
sigma_y = sqrt(Sigma_yy)
```

color 权重直接使用 color 的欧氏长度：

```text
w_c = ||c||_2
```

如果需要考虑与背景或后方颜色的对比，则使用：

```text
w_c = ||c - c_ref||_2
```

这里直接使用颜色向量长度，不再做除以 3 或 clamp 到 `[0,1]`。

最大可见变化：

```text
M_x = w_c * o * exp(-0.5) / sigma_x
M_y = w_c * o * exp(-0.5) / sigma_y
```

理想采样间隔：

```text
s_x = epsilon / M_x
s_y = epsilon / M_y
```

档位：

```text
r_i = 1    if s_i < 2
r_i = 2    if 2 <= s_i < 4
r_i = 4    if s_i >= 4
```

最终：

```text
R_g = (r_x, r_y)
```

### 14.2 代码参数

`vrs_rate_benchmark.py` 新增：

```text
--rate_formula gradient | formula
--formula_mode full | axes
```

- `gradient`：使用实测最大逐像素变化；
- `formula`：使用上述基于长短轴、opacity、color 的闭式公式；
- `formula_mode=full`：使用 `w_c * opacity`；
- `formula_mode=axes`：只使用长短轴，`base = exp(-0.5)`。

### 14.3 Garden 阈值测试

模型：

```text
D:/AIProject/paper/gaussian-splatting/output/garden_images2_30k
```

配置：

```text
view             = 92
iteration        = 30000
scheme           = uniform
rate_formula     = formula
vrs_alpha_limit  = 1.0
min_psnr         = 0
```

结果：

| epsilon | saving | PSNR |
|---|---:|---:|
| `0.010000` | `21.1275%` | `36.270 dB` |
| `0.005000` | `12.8059%` | `37.333 dB` |
| `0.002000` | `7.3833%` | `38.409 dB` |
| `0.001000` | `5.1185%` | `39.033 dB` |
| `0.000300` | `2.6003%` | `39.725 dB` |
| `0.000100` | `1.6295%` | `40.051 dB` |
| `0.000050` | `1.2337%` | `40.143 dB` |
| `0.000030` | `1.1769%` | `40.182 dB` |

结论：

- 使用该公式（`w_c = ||c||_2`）时，`epsilon = 0.0001` 是 Garden 场景中 `PSNR > 40 dB` 的可用阈值；
- 对应理论像素节省约为 `1.63%`；
- 若需要更高节省率，可以在公式档位基础上叠加质量守卫，再由 `min_psnr` 控制最终质量。


### 14.5 只使用长短轴的 Garden 测试

配置：

```text
view           = 92
iteration      = 30000
scheme         = uniform
rate_formula   = formula
formula_mode   = axes
min_psnr       = 0
```

此时：

```text
base = exp(-0.5)
M_x  = base / sigma_x
M_y  = base / sigma_y
```

不使用 opacity，也不使用 color。

结果：

| epsilon | saving | PSNR |
|---|---:|---:|
| `0.010000` | `0.5398%` | `76.135 dB` |
| `0.050000` | `12.7974%` | `63.680 dB` |
| `0.100000` | `32.1410%` | `55.104 dB` |
| `0.200000` | `54.7294%` | `45.670 dB` |
| `0.250000` | `60.9060%` | `42.980 dB` |
| `0.300000` | `65.2569%` | `40.822 dB` |

结论：

- 只使用长短轴时，`epsilon = 0.3` 仍是 `PSNR > 40 dB` 的可用设置；
- 在 `epsilon = 0.3` 下，理论像素节省约为 `65.26%`；
- 若需要保留质量余量，推荐 `epsilon = 0.25`，对应 `PSNR = 42.98 dB`、saving `60.91%`。


### 14.4 Saving rate 的定义

`vrs_sample_count` 和 `full_pixel_count` 定义：

```text
full_pixel_count = sum_g |P_g|
```

其中 `P_g` 是高斯 `g` 中 `alpha >= alpha_threshold` 的覆盖像素。

#### uniform 方案（图元粒度）

```text
vrs_sample_count(g) = |P_g| / (r_x * r_y)
```

粗采样网格锚定在高斯 `g` 自己的投影中心（见 10.7.1），不做屏幕 block 对齐与截断，因此样本数是解析值：每 `r_x * r_y` 个覆盖像素折算 1 个粗样本。

#### interior 方案

```text
vrs_sample_count(g)
= sum_{p in P_g} 1 / (r_x(p) * r_y(p))
```

即每个覆盖像素按其档位折算的等效全分辨率样本数。

#### 整体 saving rate

```text
saving_rate = 1 - sum_g vrs_sample_count(g) / sum_g full_pixel_count(g)
```

这是一个像素加权的全局比例：

- 不是各高斯 saving 的简单平均；
- 在图元粒度模型下它同时是 **FS 线程节省率**：分子是逐图元 VRS 的 shading 求值数，分母是全像素逐点求值数；
- `raw_saving_rate` 是未启用质量守卫的理论值；
- 如果质量守卫把某个方案回退到 `1x1`，则最终 `saving_rate = 0`。
