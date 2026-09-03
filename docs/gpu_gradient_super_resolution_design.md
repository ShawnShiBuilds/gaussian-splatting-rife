# 纯 GPU 的 3DGS 渲染期梯度超分设计

## 1. 范围和约束

本方案参考 3DGS³ 的 Gradient-Aware Super-Sampling 思路，但只改渲染路径：低
分辨率 3DGS 光栅化同步输出屏幕空间颜色梯度，随后由无需训练的 CUDA Hermite
重建器生成 `S` 倍图像。

```text
3D Gaussians
    |
    v
CUDA rasterizer (H x W)
    |-- RGB             [3, H, W]
    |-- dRGB/dx,dRGB/dy [6, H, W]
    |-- inverse depth   [1, H, W]
    `-- opacity         [1, H, W]
              |
              v
edge-aware bicubic Hermite CUDA kernel
              |
              v
high-resolution RGB [3, S*H, S*W]
```

必须满足以下约束：

- 不修改训练入口、训练参数、损失函数、数据集或 3DGS 优化流程。
- 不扩展 rasterizer backward；新增梯度和超分输出仅用于 inference mode。
- 不引入需要本仓库训练的网络或权重。
- 帧内 RGB、梯度、几何特征和超分结果始终驻留 GPU，不做 host readback。
- 第一版只做单帧空间超分，不做帧插值、history warp 或 ConvGRU。

## 2. 与 3DGS³ 的关系

3DGS³ 使用颜色及其水平、垂直屏幕梯度，通过 `3 x 3` 邻域形成
Hermite-inspired super-sampling 特征。论文给出的颜色导数为：

```text
dI/dx = sum_i c_i * ((dT_i/dx) * alpha_i + T_i * d(alpha_i)/dx)
dI/dy = sum_i c_i * ((dT_i/dy) * alpha_i + T_i * d(alpha_i)/dy)
```

论文后续使用学习式卷积和时序 refinement。本方案只采用其“在 compositing 中
累计解析梯度”和“使用局部颜色及梯度重建子像素”两个原则，以确定性的二维
bicubic Hermite 插值代替学习式模块。因此这是适合当前仓库约束的渲染期方案，
不是 3DGS³ 网络的完整复现。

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

当 `alpha_raw >= 0.99` 时，沿用 `min` 的分段定义，将 alpha 导数设为 0。被
`power > 0`、`alpha < 1/255` 或当前 early termination 跳过的 Gaussian 也不参与
颜色和梯度累计。阈值处不可微，数值验证需避开其邻域。

### 3.2 同一 pass 递推

启用超分的 kernel specialization 为每个像素线程增加：

```text
T, dTdx, dTdy
C[3], dCdx[3], dCdy[3]
```

初值为 `T=1`，其他量为 0。每个有效 Gaussian 必须使用旧透射率按下列顺序
更新：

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

不能先更新 `T` 再计算梯度，否则会多乘一次 `(1-alpha)`。最终背景项也要参与
导数：

```text
I[ch]     = C[ch]    + T    * background[ch]
dI[ch]/dx = dCdx[ch] + dTdx * background[ch]
dI[ch]/dy = dCdy[ch] + dTdy * background[ch]
opacity   = 1 - T
```

该实现保持“一线程一像素”，不需要 atomic 或跨线程规约。新增 8 个 float 累计
量可能降低 occupancy，需检查 register count 和 local-memory spill。透射率及其
导数必须用 FP32 累计；输出可在后续 kernel 中转换为 FP16。

### 3.3 `dFdx/dFdy` 参考实现

CUDA 没有 GLSL fragment quad 的 `dFdx/dFdy` intrinsic。可实现独立的 tiled
finite-difference kernel 作为调试和回退路径：

```text
dx[:, y, x] = 0.5 * (rgb[:, y, x+1] - rgb[:, y, x-1])
dy[:, y, x] = 0.5 * (rgb[:, y+1, x] - rgb[:, y-1, x])
```

边界使用单边差分。该 kernel 输出与解析梯度相同的 `[6,H,W]` contract，可用于
打通渲染路径和定位导数符号、背景项错误。生产默认采用解析梯度，因为它直接
表示连续 Gaussian 场的导数，且不增加一次全图读写。

### 3.4 坐标和颜色约定

- 梯度单位为每个低分辨率像素的颜色变化，即 `dI/dx_lr`、`dI/dy_lr`。
- 梯度在 exposure 和最终 RGB clamp 前定义。线性 exposure 必须同时作用于 RGB
  和两个梯度向量。
- 超分 kernel 的输入为 linear RGB；输出完成后再执行显示颜色空间转换和 clamp。
- 若渲染器启用抗锯齿或其他改变 Gaussian conic/opacity 的逻辑，梯度必须使用
  同一有效 `conic_opacity`，不能从原始参数重新计算。

## 4. 渲染接口集成

### 4.1 不影响训练的隔离方式

底层使用 `renderCUDA<CHANNELS, WRITE_GRADIENT>` 编译期模板分派：

- `WRITE_GRADIENT=false`：现有训练和普通渲染调用，代码路径和三元返回值不变。
- `WRITE_GRADIENT=true`：仅由新增 inference API 调用，输出 RGB、解析梯度、逆
  深度和 opacity，并立即进入超分 kernel。

仅传空 gradient 指针不足以保证编译器消除梯度寄存器，所以必须使用编译期
specialization。新增 `_C.rasterize_gaussians_sr`，不要修改现有 autograd
function 的 backward 或返回契约。Python wrapper 在 `torch.inference_mode()` 下
调用该接口，并对输入执行 `detach()`，防止误入训练图。

建议上层接口为：

```python
result = render_super_resolved(
    camera,
    gaussians,
    pipeline,
    background,
    scale=4,
    method="hermite",
)

result["render"]        # float32 CUDA [3, S*H, S*W]
result["render_lowres"] # float32 CUDA [3, H, W]，可选调试输出
result["depth"]         # float32 CUDA [1, H, W]
```

默认不向 Python 暴露 gradient/opacity，减少 tensor 生命周期。C++ launcher 将
rasterizer 的临时 CUDA tensor 直接传给 Hermite kernel；`debug_aux=True` 时才将
它们加入 result。

### 4.2 修改范围

| 文件 | 修改 |
| --- | --- |
| `cuda_rasterizer/forward.cu`, `forward.h` | 新增解析梯度 specialization |
| `cuda_rasterizer/rasterizer_impl.cu`, `.h` | 增加 inference-only forward launcher |
| `cuda_rasterizer/rasterizer.h` | 声明 SR forward，不改 backward |
| `rasterize_points.cu`, `rasterize_points.h` | 分配临时 CUDA tensor，调用 SR kernel |
| `cuda_rasterizer/super_resolution.cu`, `.h` | 新增 Hermite 超分 kernel |
| `ext.cpp` | 新增 `rasterize_gaussians_sr` binding |
| `diff_gaussian_rasterization/__init__.py` | 新增非 autograd 的 inference wrapper |
| `gaussian_renderer/__init__.py` | 新增 `render_super_resolved`，现有 `render` 不变 |
| 渲染脚本/viewer 调用点 | 用显式开关选择 SR 路径并设置目标 scale |

## 5. 无训练的梯度 Hermite 超分

### 5.1 子像素映射

对高分辨率像素中心 `(xh,yh)`，使用 half-pixel convention 映射到低分辨率：

```text
x = (xh + 0.5) / S - 0.5
y = (yh + 0.5) / S - 0.5
x0 = floor(x), x1 = x0 + 1, u = x - x0
y0 = floor(y), y1 = y0 + 1, v = y - y0
```

图像边界 clamp 到最近低分辨率像素，并将越界方向的 tangent 设为 0，避免边界
外推。该约定需与相机缩放和参考 bicubic 实现保持一致。

目标尺寸不能被 `S` 整除时，LR 画布使用 `ceil(W/S) x ceil(H/S)`，得到略大的
虚拟 HR 画布。上层对投影的 NDC x/y 分量施加 scale + offset，使目标像素中心在
虚拟画布中心裁剪区内保持原投影位置，最后在 GPU tensor 上裁回目标 H/W；不能只
向上取整再从左上角裁剪，否则会改变有效视场和投影中心。

### 5.2 Bicubic Hermite patch

每个 HR 像素读取低分辨率 cell 四个角的：

```text
f00, f10, f01, f11       # RGB
fx00, fx10, fx01, fx11   # dRGB/dx
fy00, fy10, fy01, fy11   # dRGB/dy
fxy00, fxy10, fxy01, fxy11
```

解析 rasterizer 不直接输出混合导数。用相邻一阶导数的对称估计，并取两种估计
的平均，以使用 `3 x 3` 邻域并降低噪声：

```text
fxy(x,y) = 0.25 * (
    fx(x,y+1) - fx(x,y-1) +
    fy(x+1,y) - fy(x-1,y)
)
```

边界改用单边差分。随后对每个 RGB 通道计算标准 bicubic Hermite patch：

```text
h(t) = [2t^3-3t^2+1, t^3-2t^2+t, -2t^3+3t^2, t^3-t^2]

P = [ f00   fy00   f01   fy01
      fx00  fxy00  fx01  fxy01
      f10   fy10   f11   fy11
      fx10  fxy10  fx11  fxy11 ]

rgb_h = h(u) * P * transpose(h(v))
```

这里 `h` 的排列与矩阵布局必须成对实现，并以 constant/ramp 单元测试锁定，避免
行列转置错误。所有 derivative 都以 LR pixel 为单位，因此不额外乘 `S`。

### 5.3 深度和透明度边界保护

Hermite 会跨越 cell 插值，前景/背景或遮挡边界处可能产生错误混色。每个 HR
像素先计算四角兼容性：

```text
valid_i = opacity_i >= alpha_min
depth_edge = abs(q_i - q_ref) > tau_q * max(abs(q_ref), q_floor)
alpha_edge = abs(opacity_i - opacity_ref) > tau_alpha
```

当前 rasterizer 的 depth 输出实际为 `sum_i((1/z_i) * alpha_i * T_i)`，不是已经
归一化的表面逆深度。因此先在 kernel 寄存器中计算
`q = weighted_inverse_depth / max(opacity, alpha_min)`，再执行上面的兼容性判断；
不需要生成额外的全图 tensor。选择距离 HR 样本最近且有效的角作为 `ref`。
建议初值：`alpha_min=1/255`、`tau_q=0.10`、
`tau_alpha=0.30`，均为渲染参数而非训练参数。较低阈值会把平滑的透明度和混合
逆深度渐变误判为遮挡边界，使大范围区域退化到 fallback。

- 四角兼容：使用完整 Hermite patch。
- 检测到边界：只在与 `ref` 兼容的样本间做归一化 bilinear；无兼容邻居时采用
  nearest `ref`。
- 全部为背景：普通 bilinear RGB，避免无几何背景出现块状边界。

这会牺牲遮挡边界处少量锐度，但避免跨深度表面的颜色 ringing。

### 5.4 Tangent 限制和过冲抑制

解析 Gaussian 梯度在 alpha clamp/cutoff 附近可能很大。对每条 cell edge 和每个
颜色通道，使用 monotone cubic limiter：

```text
delta = f1 - f0
if abs(delta) < epsilon or m0*delta <= 0: m0 = 0
if abs(delta) < epsilon or m1*delta <= 0: m1 = 0
scale = min(1, 3*abs(delta) / max(abs(m0)+abs(m1), epsilon))
m0 *= scale
m1 *= scale
```

分别限制 x/y tangents。最终结果 clamp 到兼容邻域 RGB 的
`[min-epsilon_color, max+epsilon_color]`，建议 `epsilon_color=1/1024`。混合导数
也限制到四角一阶导数绝对值上界，避免孤立 fxy 尖峰。

### 5.5 CUDA kernel 组织

- 一个 thread 输出一个 HR pixel；block 建议从 `16 x 16` 开始 profile。
- 第一版直接通过只读缓存访问 LR RGB/gradient/depth/opacity，保持实现简单且减少
  shared-memory occupancy 压力。若 Nsight 证明邻域读取受 DRAM 带宽限制，再加入
  带 1 像素 halo 的 shared-memory tile。
- RGB 与 gradient 以 planar tensor 接入，shared memory 中可重排为 `float4`/
  `half4`；第一版全部用 FP32 验证，再评估 FP16 输入、FP32 插值。
- `S` 提供 2 和 4 的模板 specialization，避免内层动态除法和分支。
- Hermite、edge fallback 和最终 clamp 在同一 kernel 完成，不产生中间 HR tensor。

## 6. GPU 调度和运行时开关

- PyTorch CUDA 扩展必须使用 current CUDA stream，不引入 default-stream 隐式同步。
- 禁止每帧 `.cpu()`、`.numpy()`、host memcpy 和 `cudaDeviceSynchronize()`。
- viewer 优先使用 CUDA/OpenGL interop surface 或 external semaphore 显示 HR 输出。
- 分辨率稳定后可 capture CUDA graph；resize 或 scale 改变时重新 capture。

建议运行参数：

```text
--super-resolution {off,hermite,bilinear}
--super-resolution-scale {2,4}
--sr-depth-threshold 0.10
--sr-opacity-threshold 0.30
--sr-debug-aux
```

`off` 必须调用原渲染路径。任何 SR kernel launch/CUDA error 都应终止当前调用并
报告错误；不要在错误后静默显示未初始化 buffer。显式选择 `bilinear` 可用于性能
和质量基线。

## 7. 性能与显存预算

以 `960 x 540` LR、`4x` 超分为例：

- 六通道 gradient FP32 约 `11.9 MiB`。
- inverse depth 与 opacity FP32 合计约 `4.0 MiB`。
- 3840 x 2160 RGB FP32 输出约 `94.9 MiB`；若显示链支持 FP16 surface，可降低
  输出带宽和显存，但需验证颜色精度。

目标按具体 GPU 和场景测量，不引用论文硬件结果作为承诺：

- 解析梯度使 LR rasterizer 时间增加不超过 25%。
- Hermite kernel 不产生额外全分辨率中间图像。
- 整体 `4x` 路径相对原生 4K rasterization 至少有 1.5 倍吞吐提升。
- 质量不低于同坐标约定的 bicubic，edge-mask 指标应有改善。

若同 pass 梯度的 register spill 超出预算，可切换 finite-difference kernel。两者
保持同一超分输入 contract，不影响上层渲染接口。

## 8. 验证计划

### 8.1 解析梯度

1. 单 Gaussian、无 clamp、非黑背景：解析导数对比 `epsilon=1e-3` 的 central
   finite difference，覆盖中心、椭圆长短轴和尾部。
2. 多 Gaussian 和不同深度顺序：验证 `dT` 递推。
3. 纯背景或常量颜色：梯度应为 0。
4. 非零背景：验证 `dT * background` 项。
5. alpha clamp、cutoff 和 early-out 附近：确认有限值并标记分段边界。
6. CUDA 对比小尺寸 FP64 reference，检查绝对误差和相对误差。

以上是独立渲染测试，不接入训练或 autograd。

### 8.2 Hermite 超分

- constant：输出严格保持常量。
- x/y/xy linear ramp：在非边界区域误差接近浮点精度。
- quadratic patch：锁定 derivative 单位、矩阵布局和 half-pixel convention。
- impulse、checkerboard、斜边和细线：检查 ringing 和亚像素相位。
- 前后景深度阶跃、透明物体边缘：确认启用 fallback，无跨表面颜色过冲。
- `S=2/4`、奇数 H/W、非 16 对齐尺寸和所有图像边界。
- 解析梯度与 finite difference 两种输入均无 NaN/Inf。

### 8.3 系统验收

- 比较 LR bilinear、LR bicubic、LR Hermite、原生 HR rasterization 的 PSNR、SSIM、
  edge-mask PSNR、平均/尾延迟和显存峰值。
- Nsight Systems 确认无 host pixel copy 和 device-wide synchronization。
- Nsight Compute 检查 raster gradient specialization 的 register、occupancy、DRAM
  throughput、spill，以及 Hermite kernel 的 shared-memory bank conflict。
- `--super-resolution off` 的输出和性能与修改前保持一致。

### 8.4 当前实现验证结果

在 RTX 3080、PyTorch 2.6.0+cu124 上编译 CUDA 扩展后运行：

```powershell
$env:PYTHONPATH=(Resolve-Path 'submodules\diff-gaussian-rasterization').Path
python -m unittest tests.test_gradient_super_resolution_reference `
  tests.test_gradient_super_resolution_cuda -v
```

共 12 项测试通过，覆盖解析 compositing gradient、CUDA/reference 一致性、常量
保持、深度边缘 fallback、原 forward 低分辨率结果一致性，以及完整 raster + SR
路径和空场景。当前合成测试结果为：

| 场景 | Bilinear PSNR | Hermite PSNR | 增益 |
| --- | ---: | ---: | ---: |
| 解析平滑信号，4x | 57.315 dB | 71.314 dB | +13.999 dB |
| 解析多 Gaussian，4x | 59.037 dB | 71.364 dB | +12.327 dB |
| CUDA raster 对原生 HR raster，4x | 49.315 dB | 50.626 dB | +1.311 dB |

最后一项包含低分辨率 rasterizer 固有的 `0.3` pixel covariance，与原生 HR
rasterizer 的低通尺度不同，因此它比连续解析场景更接近实际误差。小型四
Gaussian 场景的 LR raster + Hermite 4x 测得约 `1.0-2.2 ms/frame`；该数值只用于
确认 GPU 路径可计时，不作为真实场景吞吐结论。仓库内没有已训练场景，真实数据集
的 PSNR/SSIM、显存峰值和 Nsight profiling 仍属于后续系统基准。

## 9. 实施顺序

| 阶段 | 交付 | 退出条件 |
| --- | --- | --- |
| R0 | CUDA finite difference + bilinear | inference API 和纯 GPU 数据流打通 |
| R1 | rasterizer 同 pass 解析 RGB gradient | 数值差分/reference 测试通过 |
| R2 | bicubic Hermite CUDA kernel | constant/ramp/边界测试通过 |
| R3 | depth/opacity fallback 与 limiter | 遮挡边界无明显 ringing |
| R4 | viewer/渲染脚本开关与 profiling | SR off 无回归，4x 达到性能目标 |

运行时回退顺序：

```text
analytic gradient + Hermite available -> Hermite SR
else finite difference available       -> Hermite SR
else                                   -> bilinear
```

## 10. 风险

- **梯度符号或透射率顺序错误**：用单 Gaussian 和非零背景数值差分锁定。
- **alpha 分段造成尖峰**：使用 monotone limiter 和邻域范围 clamp。
- **跨遮挡边界混色**：使用 inverse-depth/opacity compatibility fallback。
- **register spill 抵消收益**：编译期隔离原 kernel，必要时回退第二 pass 差分。
- **Hermite shared memory 过大**：按实际 occupancy 调整 block，必要时使用 texture/
  read-only cache 版本。
- **显示链路发生 host copy**：以 CUDA interop 和 profiler 作为验收条件。

## 11. 参考

- [3DGS³: Joint Super-Sampling and Frame Interpolation for Real-Time Large-Scale 3DGS Rendering](https://arxiv.org/abs/2605.11489)
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
