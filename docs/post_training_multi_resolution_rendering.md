# 训练后模型多分辨率渲染与测试集成设计

## 1. 结论与范围

本设计面向**已经训练完成的模型**，目标是让同一份模型能在不同输出分辨率下稳定渲染，并把这个能力接入本工程的测试体系。

核心原则来自 `Mip_Splatting_resolution_and_training_analysis.md`：

- 世界空间 Gaussian 参数不随渲染分辨率变化。
- `filter_3D` 若存在，训练后固定，不随渲染分辨率重算。
- 2D Mip filter 若使用官方像素方差单位，`kernel_size = 0.1` 保持不变。
- 真正需要随分辨率变化的是相机与屏幕空间参数：
  - `image_width / image_height`
  - `focal_x / focal_y` 或等价的 FOV + 目标尺寸
  - projection matrix
  - tile grid
  - `subpixel_offset` 的形状
- 不应通过缩放 Gaussian scale / rotation / SH 来“适配”分辨率。

本文件是设计稿，不直接改变当前运行行为。

---

## 2. 本工程现状与边界

当前工程主体是 3DGS / Opacity-SH 实验代码，不是完整 Mip-Splatting 实现：

- `scene/camera_utils.py::loadCam` 已经能根据 `args.resolution` 生成不同尺寸的 `Camera`。
- `scene/cameras.py::Camera` 保存 `image_width / image_height / FoVx / FoVy`，并用 FOV 重建投影。
- `gaussian_renderer/__init__.py::render` 把目标尺寸、FOV、投影矩阵传给 CUDA rasterizer。
- `submodules/diff-gaussian-rasterization` 是标准 3DGS rasterizer，不包含完整 Mip-Splatting 的：
  - `filter_3D`
  - 2D Mip filter
  - `subpixel_offset`
- 当前 `PipelineParams` 已有 `antialiasing` 字段，但 `render()` 构造 `GaussianRasterizationSettings` 时没有把 `pipe.antialiasing` 传进去；这是一个集成前需要修复的现有缺口。

因此本设计分成两层：

1. **基础层：本工程现有 3DGS / Opacity-SH 模型的多分辨率渲染**
   - 不引入 Mip filter。
   - 只保证相机、投影、输出尺寸、指标和测试正确。
2. **兼容层：可选的 Mip-Splatting 后处理/适配**
   - 支持带 `filter_3D` 的模型或 fused PLY。
   - 明确区分 3D smoothing filter 和 2D Mip filter。

---

## 3. 总体方案

### 3.1 输入不变

训练后模型只加载一次，渲染多分辨率时不修改以下参数：

```text
xyz
scale
rotation
SH coefficients
opacity / opacity SH coefficients
filter_3D（若存在）
```

若需要做 Mip 兼容，只允许在渲染前计算“有效参数”，不允许把结果写回训练模型。

---

### 3.2 分辨率选择

建议新增显式的多分辨率参数，避免复用语义较特殊的 `--resolution`：

```text
--render_widths 540 720 1080 1440
```

含义：

- 每个值表示目标输出宽度。
- 高度按原图宽高比缩放：
  \[
  H' = \operatorname{round}\left(H \cdot \frac{W'}{W}\right)
  \]
- 每个相机独立计算，允许不同相机高度不同。
- FOV 保持不变。
- 若需要支持横竖混合数据集，可增加：
  ```text
  --render_long_edges 720 1080
  ```
  以长边为准，避免横图和竖图的语义不一致。

不建议直接用 `--resolution 2` 表达“2 倍渲染”，因为当前 `loadCam` 对 `1/2/4/8` 有除法特判，容易造成歧义。

---

### 3.3 相机构造

每个目标分辨率重新构造 `Camera`，而不是修改已有 `Camera` 的宽高：

```python
target_resolution = (
    target_width,
    round(original_height * target_width / original_width),
)

camera = Camera(
    resolution=target_resolution,
    R=source_camera.R,
    T=source_camera.T,
    FoVx=source_camera.FoVx,
    FoVy=source_camera.FoVy,
    ...
)
```

由于当前 `Camera` 用 FOV 重建投影矩阵，保持 `FoVx / FoVy` 不变即可等价于：

```text
focal_x' = W' / (2 * tan(FoVx / 2))
focal_y' = H' / (2 * tan(FoVy / 2))
```

如果未来改成显式内参模型，则必须同时更新：

```text
focal_x / focal_y
principal point
projection matrix
```

本设计默认主点在图像中心，与当前工程一致。

---

### 3.4 渲染流程

推荐新增一个独立入口，例如：

```text
render_multires.py
```

伪代码：

```python
gaussians = GaussianModel(...)
scene = Scene(args, gaussians, load_iteration=iteration, shuffle=False)

for target_width in render_widths:
    views = rebuild_views_at_width(scene, target_width)

    for view in views:
        output = render(view, gaussians, pipeline, background)
        save_image(output["render"], output_path)
        save_image(view.original_image, gt_path)
```

实现要点：

1. 每个分辨率使用独立输出目录，避免覆盖。
2. 每次重建相机，不原地修改相机对象。
3. `Scene` 与 Gaussian 模型只加载一次。
4. `render()` 保持无状态，不缓存与分辨率相关的相机信息。
5. 如果使用深度图，深度图也必须按同一目标尺寸重采样。

---

## 4. Mip-Splatting 兼容层设计

如果后续要把 Mip-Splatting 语义接入本工程，应单独实现一个适配层，而不是混入普通 3DGS 渲染路径。

### 4.1 原始 Mip PLY

若 PLY 中带有 `filter_3D`，加载后计算：

\[
\tilde{s}_i = \sqrt{s_i^2 + f_{3D}^2}
\]

\[
\tilde{\alpha}
=
\alpha
\sqrt{
\frac{s_x^2 s_y^2 s_z^2}
{(s_x^2+f_{3D}^2)(s_y^2+f_{3D}^2)(s_z^2+f_{3D}^2)}
}
\]

其中：

- `filter_3D` 是标准差，不是方差。
- 计算结果只作为渲染输入，不写回模型。
- 渲染分辨率变化时，`filter_3D` 不变。

### 4.2 fused PLY

若使用 fused PLY：

- PLY 中的 scale 已经包含 3D filter。
- opacity 已经做过体积补偿。
- 渲染时不应再次应用 `filter_3D`。
- 只需要继续处理 2D Mip filter。

### 4.3 2D Mip filter

官方实现使用像素方差单位：

```text
kernel_size = 0.1
```

分辨率变化时保持不变。

如果自定义渲染器使用归一化坐标，则需换算：

\[
s_x^{norm} = \frac{0.1}{W^2}, \quad
s_y^{norm} = \frac{0.1}{H^2}
\]

如果使用物理传感器单位，则需按像素物理尺寸换算。

### 4.4 与 Opacity-SH 的组合

对 Opacity-SH 模型：

1. 先按视角方向计算原始 directional opacity。
2. 再乘以 3D filter 带来的体积补偿系数。
3. 2D Mip filter 的 opacity 补偿仍在 rasterizer 内完成。

示意：

```python
raw_opacity = sigmoid(eval_sh(...))
effective_opacity = raw_opacity * opacity_coef_3d
```

不能把 3D filter 补偿误当成 directional opacity 本身，也不能在 fused PLY 上二次补偿。

---

## 5. 输出组织

建议每个分辨率生成一个“伪模型目录”，便于直接复用 `metrics.py`：

```text
model_path/
  multi_resolution/
    w0540/
      test/
        ours_30000/
          renders/
          gt/
          gaussian_counts.json
    w0720/
      test/
        ours_30000/
          ...
```

这样可以直接执行：

```powershell
python metrics.py -m model_path/multi_resolution/w0540 model_path/multi_resolution/w0720
```

每个目录还应包含：

- `resolution.json`
- `camera_manifest.json`
- `render_manifest.json`
- `gaussian_counts.json`
- 可选的 `model_fingerprint.json`

`resolution.json` 至少记录：

```json
{
  "mode": "width",
  "target_width": 1080,
  "target_height": 810,
  "source_width": 2160,
  "source_height": 1620,
  "aspect_ratio_preserved": true
}
```

---

## 6. 测试集成方案

### 6.1 单元测试：分辨率映射

新增纯 CPU 测试，例如：

```text
tests/test_resolution_mapping.py
```

覆盖：

1. 目标宽度映射保持宽高比。
2. 奇数尺寸正确取整。
3. 不修改原始相机对象。
4. `long_edge` 模式对横图和竖图一致。
5. 非法输入：
   - 非正数
   - NaN
   - 目标尺寸超过原图时不崩溃，只按规则缩放。
6. `1/2/4/8` 不被误解释为除法模式。

验收：

- 输出宽高与设计公式一致。
- 原始 `Camera` 的 `image_width / image_height / FoVx / FoVy` 不变。

---

### 6.2 单元测试：投影一致性

构造同一 FOV、不同尺寸的相机，验证：

1. 归一化图像坐标下的射线方向一致。
2. `tanfovx / tanfovy` 不随分辨率变化。
3. 由 `W/H` 反推的 focal 与目标尺寸等比缩放。
4. 投影矩阵与新的 `W/H` 一致。
5. 主点仍位于图像中心。

验收：

- 归一化射线方向误差 `< 1e-6`。
- focal 缩放比例误差 `< 1e-6`。

---

### 6.3 单元测试：Mip 有效参数

若实现 Mip 兼容层，新增：

```text
tests/test_mip_effective_parameters.py
```

覆盖：

1. `effective_scale = sqrt(raw_scale^2 + filter_3D^2)`。
2. `effective_opacity` 的体积补偿。
3. `filter_3D` 是标准差，不是方差。
4. fused PLY 不二次应用 3D filter。
5. 渲染分辨率变化时：
   - raw scale 不变
   - raw opacity 不变
   - `filter_3D` 不变
   - effective scale / opacity 不变
6. Opacity-SH 的 directional opacity 与体积补偿先后顺序正确。

验收：

- 数值误差 `< 1e-7`。
- 不同分辨率下模型参数 hash 不变。

---

### 6.4 集成测试：小场景渲染一致性

新增一个可在 CI 或本机运行的 CUDA 集成测试：

```text
tests/test_multires_render_integration.py
```

建议使用极小合成场景：

- 2~5 个 Gaussian。
- 2 个相机。
- 无复杂纹理。
- 固定随机种子。
- 关闭 opacity culling 或使用固定阈值。

测试步骤：

1. 以 `W0` 渲染一版。
2. 以 `2W0` 渲染一版。
3. 将 `2W0` 结果下采样到 `W0`。
4. 比较两版图像。

验收：

- 图像尺寸完全匹配。
- 无 NaN / Inf。
- PSNR 不低于设定阈值，例如：
  - 合成简单场景：`>= 35 dB`
  - 更复杂场景：`>= 30 dB`
- Gaussian 参数 hash 不变。

这个测试能捕捉“只改 W/H、不改投影”的错误。

---

### 6.5 集成测试：输出目录与指标

新增：

```text
tests/test_multires_output_layout.py
```

验证：

1. 每个分辨率生成独立目录。
2. `renders/` 与 `gt/` 图像尺寸一致。
3. `resolution.json` 与实际图像尺寸一致。
4. `metrics.py` 能读取伪模型目录。
5. 不同分辨率之间不互相覆盖。
6. `gaussian_counts.json` 的字段完整。

可选验收：

- 对每个分辨率调用 `metrics.py` 后能生成 `results.json`。

---

### 6.6 回归测试：真实模型

在已有训练模型上执行：

```text
render_multires.py --render_widths 540 720 1080
```

对比：

1. 同一视角、不同分辨率的视觉一致性。
2. `PSNR / SSIM / LPIPS` 随分辨率的趋势。
3. Gaussian 数量统计是否稳定。
4. Opacity-SH 与 scalar baseline 的差异是否随分辨率异常放大。

验收：

- 不出现几何错位。
- 不出现明显 dilation / erosion。
- 高分辨率渲染下采样后与低分辨率渲染保持合理相似度。
- 模型参数不变。

---

### 6.7 性能测试

记录：

- 每个分辨率的渲染时间。
- 显存峰值。
- 输出图像尺寸。
- Gaussian candidate 数量。
- tile 数量。

预期趋势：

- 渲染时间大致随像素数线性增长。
- 显存峰值大致随像素数线性增长。
- 世界空间 Gaussian 数量不随分辨率变化。

---

## 7. 验收标准

### 7.1 必须满足

- 训练后模型参数在多分辨率渲染前后完全不变。
- 同一 FOV 下，投影随目标尺寸正确变化。
- 输出图像尺寸与 `resolution.json` 一致。
- 不同分辨率输出不互相覆盖。
- 单元测试与集成测试全部通过。
- 不出现 NaN / Inf。
- 现有 `render.py` 行为不被破坏。

### 7.2 Mip 兼容层额外要求

- `filter_3D` 不随渲染分辨率变化。
- `kernel_size = 0.1` 在像素单位下不变。
- fused PLY 不二次应用 3D filter。
- 3D filter 与 2D Mip filter 的 opacity 补偿均正确。

---

## 8. 风险与处理

| 风险 | 影响 | 处理 |
| --- | --- | --- |
| 只改 `image_width/height`，不改投影 | 几何错位 | 投影一致性测试 |
| 误把 Gaussian scale 随分辨率缩放 | 画面膨胀 / 伪影 | 模型参数 hash 测试 |
| 误把 `filter_3D` 当方差 | 过度平滑 | Mip 单元测试 |
| fused PLY 二次滤波 | 画面过糊 | fused PLY 测试 |
| `kernel_size` 被误缩放 | 抗锯齿语义错误 | Mip 2D filter 测试 |
| 输出目录覆盖 | 实验结果丢失 | 输出布局测试 |
| `antialiasing` 未传入 rasterizer | 参数无效或运行失败 | 修复并加入设置测试 |
| `--resolution` 语义歧义 | 实验配置错误 | 新增显式 `--render_widths` |

---

## 9. 参考文档

- `D:\AIProject\paper\docs\Mip_Splatting_resolution_and_training_analysis.md`
- 当前工程：
  - `scene/camera_utils.py`
  - `scene/cameras.py`
  - `gaussian_renderer/__init__.py`
  - `render.py`
  - `metrics.py`
  - `submodules/diff-gaussian-rasterization`
