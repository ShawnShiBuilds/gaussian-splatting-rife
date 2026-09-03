# 纯 GPU 的 3DGS 梯度感知超分设计

## 1. 目标

本方案参考 3DGS³ 的 Gradient-Aware Super-Sampling（GASS）思路，在低分辨率
3DGS 光栅化时同步输出屏幕空间颜色梯度，再由 GPU 上的超分模块生成 `S` 倍图像。
目标数据流为：

```text
3D Gaussians
    |
    v
CUDA rasterizer (1/S resolution)
    |-- RGB             [3, H, W]
    |-- dRGB/dx,dRGB/dy [6, H, W]
    |-- inverse depth   [1, H, W]
    `-- opacity         [1, H, W]
              |
              v
gradient-aware SR (CUDA baseline or TensorRT network)
              |
              v
high-resolution RGB [3, S*H, S*W]
```

这里的“纯 GPU”指帧内图像、梯度、几何特征、历史特征和超分结果始终驻留在
GPU；CPU 只提交 kernel/推理任务，不读取或重排像素数据。渲染路径中禁止
`.cpu()`、`.numpy()` 和每帧 `cudaDeviceSynchronize()`。

### 非目标

- 第一阶段不复现 3DGS³ 的帧插值模块。
- 不把 GLSL `dFdx/dFdy` 直接移植到 CUDA；CUDA 没有对应的 fragment quad
  intrinsic。
- 不声称复现论文未公开的网络通道数、训练数据和 TensorRT plugin 细节。
- 第一阶段不让超分损失反向更新 3DGS。若联合训练，梯度图输出会引入二阶导数，
  需要单独扩展 rasterizer backward。

## 2. 论文依据和工程边界

3DGS³ 将低分辨率像素颜色及其水平、垂直梯度用于 Hermite-inspired
super-sampling，并用卷积、时序 refinement 和转置卷积生成每个像素对应的
`S x S` 高分辨率块。论文给出的像素颜色导数为：

```text
dI/dx = sum_i c_i * ((dT_i/dx) * alpha_i + T_i * d(alpha_i)/dx)
dI/dy = sum_i c_i * ((dT_i/dy) * alpha_i + T_i * d(alpha_i)/dy)
```

其中前向透射率递推为 `T_(i+1) = T_i * (1 - alpha_i)`。本文档沿用该解析
梯度，但针对本仓库当前 CUDA 公式给出可直接实现的符号和更新顺序。

以下内容属于论文事实：

- GASS 使用颜色和屏幕空间颜色梯度，并使用 `3 x 3` 邻域建立局部映射。
- 论文的完整 refinement 还使用深度、法线视角项和 warped history feature。
- 训练损失由 Charbonnier 重建损失与权重 `0.1` 的 Laplacian L1 损失组成。
- 论文实现将梯度、motion 和 warping 放在 CUDA kernel 中，并使用 TensorRT 推理。

以下内容是适配本仓库的工程选择，需要通过消融实验确定：

- MVP 输入使用 RGB、六通道 RGB 梯度、逆深度和 opacity，共 11 通道。
- 网络宽度从 `C=32` 开始评估；这不是论文公开参数。
- 部署优先评估 `conv + pixel shuffle`，同时保留论文描述的 transposed
  convolution 版本做对照。pixel shuffle 可降低棋盘格风险，但属于实现调整。
- 在法线输出可用前，不阻塞空间超分；法线和 `N dot V` 放在后续里程碑。

## 3. 光栅化阶段的解析梯度

### 3.1 当前内核约定

`cuda_rasterizer/forward.cu::renderCUDA` 中每个线程负责一个像素，并按排序后的
Gaussian 顺序执行 alpha compositing。当前二维 Gaussian 使用：

```text
d = mu - p
power = -0.5 * (a*dx^2 + c*dy^2) - b*dx*dy
alpha_raw = opacity * exp(power)
alpha = min(0.99, alpha_raw)
```

其中 `p=(x,y)` 是低分辨率像素坐标，`mu` 是 Gaussian 投影中心，
`(a,b,c)` 来自 `conic_opacity.xyz`。对像素坐标求导：

```text
d(power)/dx = a*dx + b*dy
d(power)/dy = b*dx + c*dy

d(alpha)/dx = alpha_raw * d(power)/dx
d(alpha)/dy = alpha_raw * d(power)/dy
```

当 `alpha_raw >= 0.99` 时，沿用 `min` 的分段定义，将两个 alpha 导数设为 0。
当 Gaussian 被 `power > 0`、`alpha < 1/255` 或当前内核的 early termination
跳过时，它也不参与颜色和梯度累计。这些阈值处不可微，验证时应避开阈值邻域。

### 3.2 同一 pass 的递推

每个像素线程增加以下寄存器状态：

```text
T, dTdx, dTdy
C[3], dCdx[3], dCdy[3]
```

初值为 `T=1`，其他量为 0。每个有效 Gaussian 必须先保存旧透射率，再按以下
顺序更新：

```cpp
const float old_T = T;
const float old_dTdx = dTdx;
const float old_dTdy = dTdy;

const float alpha_raw = con_o.w * expf(power);
const bool alpha_clamped = alpha_raw >= 0.99f;
const float alpha = min(0.99f, alpha_raw);
const float dalpha_dx = alpha_clamped ? 0.0f
    : alpha_raw * (con_o.x * d.x + con_o.y * d.y);
const float dalpha_dy = alpha_clamped ? 0.0f
    : alpha_raw * (con_o.y * d.x + con_o.z * d.y);

const float weight = old_T * alpha;
const float dweight_dx = old_dTdx * alpha + old_T * dalpha_dx;
const float dweight_dy = old_dTdy * alpha + old_T * dalpha_dy;

for (int ch = 0; ch < 3; ++ch) {
    const float color = features[gaussian_id * 3 + ch];
    C[ch] += color * weight;
    dCdx[ch] += color * dweight_dx;
    dCdy[ch] += color * dweight_dy;
}

dTdx = old_dTdx * (1.0f - alpha) - old_T * dalpha_dx;
dTdy = old_dTdy * (1.0f - alpha) - old_T * dalpha_dy;
T = old_T * (1.0f - alpha);
```

不能先更新 `T` 再计算梯度，否则会错误地多乘一次 `(1-alpha)`。最终背景项也
必须求导：

```text
I[ch]       = C[ch]     + T     * background[ch]
dI[ch]/dx   = dCdx[ch]  + dTdx  * background[ch]
dI[ch]/dy   = dCdy[ch]  + dTdy  * background[ch]
opacity     = 1 - T
```

该方案保持“一线程一像素”，不需要 atomic、跨线程规约或第二次读取所有
Gaussian。主要成本是每线程 8 个附加 float 寄存器（`dTdx/dTdy` 和两组 RGB
导数）以及每个有效 Gaussian 的额外 FMA。实现后必须检查 register count 和
occupancy；若出现明显 spill，可将 RGB 和 gradient 写成 `float3` 并比较编译器
生成结果，不能直接以 FP16 累计透射率导数。

### 3.3 梯度坐标和颜色空间

- 输出单位定义为“每个低分辨率像素”的颜色变化，即 `dI/dx_lr`、`dI/dy_lr`。
- 若网络内部把坐标归一化到 `[-1,1]`，应在网络输入适配层显式缩放，不能在
  rasterizer 中隐式改变定义。
- 梯度在 exposure 和最终 RGB clamp 之前计算。若部署应用线性 exposure，颜色
  和梯度都乘同一 exposure scale；不要对 clamp 后颜色重新解释导数。
- 建议 rasterizer 先输出 FP32。推理入口通过 fused cast/normalize kernel 转为
  FP16，避免在 compositing 中累计 FP16 误差。

## 4. `dFdx/dFdy` 参考路径

GLSL 的 `dFdx/dFdy` 通常来自相邻 fragment invocation 的差分，适合验证“图像
梯度是否有助于超分”，但它不是 Gaussian 连续函数的解析导数，而且在分支和
边界处有实现相关语义。CUDA 中可提供独立的 tiled finite-difference kernel：

```text
dx[:, y, x] = 0.5 * (rgb[:, y, x+1] - rgb[:, y, x-1])
dy[:, y, x] = 0.5 * (rgb[:, y+1, x] - rgb[:, y-1, x])
```

边界使用单边差分。kernel 用 shared-memory halo 读取 RGB，输出同样的
`[6,H,W]` tensor contract。它有三个用途：

1. 在解析梯度完成前打通 SR 数据流。
2. 作为训练消融基线，比较 image finite difference 与 analytic gradient。
3. 快速发现解析公式、背景项或坐标符号错误。

生产默认采用解析梯度，因为它在一次 compositing 中得到连续 Gaussian 场的
导数，不会增加第二次全图读写，且更符合 3DGS³ 的推导。

## 5. Rasterizer 接口改造

### 5.1 修改范围

实现解析梯度时需要沿现有调用链增加可选输出：

| 文件 | 修改 |
| --- | --- |
| `cuda_rasterizer/forward.cu`, `forward.h` | 累计并写出六通道梯度 |
| `cuda_rasterizer/rasterizer_impl.cu`, `.h` | 将 gradient pointer 传入 render |
| `cuda_rasterizer/rasterizer.h` | 扩展 forward 签名 |
| `rasterize_points.cu`, `rasterize_points.h` | 分配 CUDA tensor 并返回 |
| `ext.cpp` | pybind tuple 与 C++ 声明保持一致 |
| `diff_gaussian_rasterization/__init__.py` | 暴露可选输出并保存 backward context |
| `gaussian_renderer/__init__.py` | 向上层返回 `screen_gradient` 和 `opacity` |

### 5.2 Tensor contract

建议新增接口而不是无条件改变所有训练调用：

```python
result = render(
    camera,
    gaussians,
    pipeline,
    background,
    return_screen_gradients=True,
)

result["render"]          # float32 CUDA [3, H, W]
result["screen_gradient"] # float32 CUDA [6, H, W]
                              # channels: dx.RGB, dy.RGB
result["depth"]           # float32 CUDA [1, H, W], current inverse depth
result["opacity"]         # float32 CUDA [1, H, W], 1-final_T
```

底层 kernel 使用 `renderCUDA<CHANNELS, WRITE_GRADIENT>` 编译期模板分派。
`WRITE_GRADIENT=false` 的 specialization 完全不声明梯度累计变量，确保普通训练
不承担额外寄存器和显存开销；仅传空指针不足以保证编译器消除寄存器。

为避免改变现有 autograd function 的固定三元返回契约，建议新增
`_C.rasterize_gaussians_with_aux` 和对应的只用于前向推理/数据生成的 Python
wrapper，返回 `(color, radii, depth, gradient, opacity)`。旧
`_C.rasterize_gaussians` 继续分派原 specialization 并保持原返回值。opacity 可在
aux specialization 中由已有 `final_T` 直接写入独立输出 tensor，不增加
compositing pass。

MVP 将 `screen_gradient` 视为不可求导的辅助输入。若要联合训练 SR 和 3DGS，
`grad_out_screen_gradient` 对 Gaussian 参数的反传包含屏幕导数与参数导数的混合
二阶项，不能静默忽略。应新增明确的 joint-training mode，并用 PyTorch 小场景
参考实现验证其 backward。

## 6. 超分模块

### 6.1 输入预处理

空间 MVP 输入为：

```text
x = concat(
    rgb,                         # 3
    clamp(drgb_dx, -gmax, gmax), # 3
    clamp(drgb_dy, -gmax, gmax), # 3
    normalized_inverse_depth,    # 1
    opacity                      # 1
)                               # [B, 11, H, W]
```

`gmax` 用训练集 percentile（例如 P99.9）确定并固化到模型配置；深度只在
`opacity > epsilon` 的位置归一化，空背景置 0。预处理应由一个 fused CUDA
kernel 完成 FP32 到 FP16 转换、裁剪和拼接，避免多个临时 tensor。

### 6.2 固定 Hermite 基线

先实现无训练的 CUDA baseline，用于验证梯度信息和整条 GPU pipeline：

1. 每个高分辨率样本映射到低分辨率坐标。
2. 读取周围 `3 x 3` RGB、`dRGB/dx` 和 `dRGB/dy` tile。
3. 在主插值方向使用 cubic Hermite basis，根据局部 gradient magnitude 调整
   tangent，并以正交方向的插值补齐二维结果。
4. 用邻域 RGB 的 min/max 对结果做范围约束，抑制边缘过冲。
5. opacity 低于阈值或梯度异常时退化到 bicubic/bilinear。

这一路径必须与普通 bicubic 共用输入和输出 contract。它用于正确性测试和性能
下界，不应被描述成对论文学习式 GASS 的完整复现。

### 6.3 GASS 风格生产网络

建议的第一版空间网络：

```text
[B, 11, H, W]
  -> Conv3x3(11, C) + SiLU
  -> 4 x residual block(Conv3x3, SiLU, Conv3x3)
  -> Conv3x3(C, 3*S*S)
  -> PixelShuffle(S)
  -> RGB residual + bilinear(rgb)
  -> [B, 3, S*H, S*W]
```

起始超参为 `C=32`、`S in {2,4}`，并与 `C=48`、论文式 transposed convolution
做消融。网络直接输出 RGB residual，使零初始化输出等于 bilinear，便于训练
稳定和故障回退。

完整 refinement 阶段再增加：

```text
current spatial feature + warped previous feature
  -> ConvGRU
  -> delta_feature
  -> current feature + delta_feature
  -> upsampling head
```

历史 feature 必须在场景切换、相机 teleport、分辨率/scale 改变、曝光模式改变和
丢帧后清空。无可靠 motion vector 前不要启用历史融合；错误 warping 通常比纯
空间模型产生更明显的拖影。后续可参考 RaDe-GS 风格输出 normal，并加入
`N dot V`、motion 和 disocclusion mask。

### 6.4 GPU 调度

- PyTorch 扩展使用当前 CUDA stream，不创建隐式 default-stream dependency。
- TensorRT execution context 绑定同一 stream；输入可直接绑定 rasterizer 输出或
  fused-preprocess 输出地址。
- 模型 engine 按 `(S,H,W,dtype)` 缓存 optimization profile，resize 时异步重建或
  选择已有 profile。
- 展示端优先使用 CUDA/OpenGL interop surface 或 external semaphore；不经过
  pageable host memory。
- CUDA graph 只在分辨率、tensor address 和控制流稳定后启用。

## 7. 训练方案

### 7.1 数据

对同一相机和同一冻结 3DGS 模型生成配对数据：

- GT：以目标分辨率直接渲染的 RGB，或有严格相机标定的原始高分辨率图像。
- LR：将相机内参和 viewport 同比缩小 `S` 倍后直接 rasterize；不能仅把 GT
  下采样，否则无法覆盖 3DGS 低分辨率 rasterization 的误差分布。
- 输入：LR RGB、解析梯度、逆深度、opacity；finite difference gradient 作为
  独立消融组。
- 增强：曝光、背景颜色和轻微相机扰动，但 RGB 与 gradient 必须应用一致的线性
  颜色变换。

划分必须按 scene/camera 隔离，避免相邻视角泄漏。可先按论文思路在单场景验证，
再做跨场景训练和逐场景 fine-tune 的对照。

### 7.2 损失

沿用论文描述：

```text
L_char = mean(sqrt((pred - gt)^2 + epsilon^2))
L_lap  = mean(abs(Laplacian(pred) - Laplacian(gt)))
L      = L_char + 0.1 * L_lap
```

建议 `epsilon=1e-3` 作为起始值并记录到 checkpoint metadata。可增加低权重 temporal
consistency loss，但只能在 motion/occlusion 有可靠监督后启用，且必须单独报告
对静态质量和拖影的影响。

## 8. 性能与显存预算

以 `960 x 540` LR、`4x` 超分、batch 1 为例：

- 六通道 gradient FP32 约 `11.9 MiB`，FP16 约 `5.9 MiB`。
- 11 通道 fused network input FP16 约 `10.9 MiB`。
- `C=32` 的 LR feature FP16 约 `31.6 MiB`；加入 ConvGRU history 后至少再增加
  一份同尺寸状态。

实现后按 GPU 型号分别记录：rasterizer、gradient overhead、preprocess、SR 和
display interop 的 CUDA event 时间。验收目标应基于现有 rasterizer 基线设置，
例如：

- 解析梯度使 LR rasterizer 时间增加不超过 25%。
- 整体 `4x` 路径相对原生 4K rasterization 至少有 1.5 倍吞吐提升。
- PSNR/SSIM 不低于同尺度 bicubic，并显著改善边缘区域指标。

这些是项目门槛，不是 3DGS³ 论文结果承诺。若寄存器压力导致 rasterizer 超过
预算，可回退到 fused finite-difference kernel，并保留相同 SR 接口。

## 9. 验证计划

### 9.1 梯度正确性

1. 单 Gaussian、无 clamp、非黑背景：解析导数对比 `epsilon=1e-3` 的 central
   finite difference，分别覆盖中心、椭圆长短轴和尾部。
2. 多 Gaussian：覆盖不同深度顺序和半透明叠加，确保 `dT` 递推正确。
3. 纯背景或常量颜色：梯度应为 0。
4. 非零背景：验证最终 `dT * background` 项。
5. alpha clamp、`1/255` cutoff 和 `T<1e-4` 附近：确认数值有限，并在误差统计中
   标记分段边界。
6. CUDA 输出对比一个小尺寸 FP64 PyTorch/CPU reference；容差按绝对误差和相对
   误差共同判断。

### 9.2 超分正确性

- constant、linear ramp：Hermite 输出应保持常量/线性趋势。
- impulse、checkerboard、斜边和细线：检查 ringing、checkerboard artifact 和
  亚像素相位。
- 梯度通道置零/打乱/换成 finite difference：确认网络确实使用梯度，而不是只做
  RGB super-resolution。
- `S=2/4`、奇数 H/W、非 16 对齐尺寸和图像边界。
- camera cut、resize 和 scene reset 后 history 清零，无旧帧残影。

### 9.3 系统验收

- 报告全图和 edge-mask 下的 PSNR、SSIM、LPIPS。
- 用 Nsight Systems 确认 raster、preprocess、TensorRT、interop 在预期 stream 上，
  帧间无 host memcpy 和 device-wide synchronize。
- 用 Nsight Compute 检查 gradient 版本的 register、occupancy、DRAM throughput 和
  local-memory spill。
- 与 LR bicubic、LR fixed Hermite、LR neural SR、原生 HR rasterization 四组比较
  质量、平均/尾延迟和显存峰值。

## 10. 里程碑

| 阶段 | 交付 | 退出条件 |
| --- | --- | --- |
| M0 | CUDA finite-difference gradient + bicubic/Hermite baseline | 数据全程 GPU，基础图案测试通过 |
| M1 | rasterizer 同 pass 解析 RGB gradient | 与数值差分和 reference 对齐，无 NaN/Inf |
| M2 | 固定 Hermite CUDA SR | 优于 bilinear 边缘质量，性能达到实时预算 |
| M3 | 空间 GASS 风格网络 + TensorRT | 指标优于 bicubic/Hermite，profile 无 host copy |
| M4 | normal、motion、warp、ConvGRU refinement | camera cut/disocclusion 测试无明显拖影 |
| M5 | 可选联合训练 | 二阶 backward 有数值梯度测试，不影响旧训练路径 |

每个阶段保留上一阶段作为运行时 fallback。默认策略可按能力选择：

```text
TensorRT engine available -> neural SR
else analytic gradient available -> fixed Hermite SR
else -> bicubic
```

## 11. 主要风险

- **解析梯度符号或透射率顺序错误**：用单 Gaussian 和非零背景的数值差分锁定。
- **alpha 分段造成尖峰**：训练时裁剪/归一化 gradient，并保留 opacity 供网络判断。
- **register spill 抵消低分辨率收益**：按实际 SASS/profile 决定同 pass 或第二 pass。
- **深度边界归一化不稳定**：以 opacity mask 做 robust scene-local normalization。
- **转置卷积棋盘格**：与 resize-conv/pixel shuffle 对照，默认采用伪影更小者。
- **时序拖影**：空间版本先上线；motion、occlusion 和 reset 机制齐备后再启用 GRU。
- **联合训练错误地丢弃梯度图反传**：MVP 明确冻结 3DGS，并在 API 层阻止该模式。

## 12. 参考

- [3DGS³: Joint Super-Sampling and Frame Interpolation for Real-Time Large-Scale 3DGS Rendering](https://arxiv.org/abs/2605.11489)
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [Upscale-GS](https://arxiv.org/abs/2503.08541)
- [RaDe-GS](https://arxiv.org/abs/2406.01467)
