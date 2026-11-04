# 原始 3D Gaussian 低分辨率渲染优化方法整理

## 1. 目标与约束

本方案只讨论**原始 3D Gaussian Splatting 模型**，即 PLY 中只包含：

- `x / y / z`
- `scale_0 / scale_1 / scale_2`
- `rot_0 / rot_1 / rot_2 / rot_3`
- `opacity`
- `f_dc_*`
- `f_rest_*`

不使用 Mip-Splatting 独有字段，也不要求：

- `filter_3D`
- fused PLY
- 训练阶段额外采样率记录
- 重新训练

目标是：**训练后模型直接用于低分辨率渲染，并尽量减少 aliasing、erosion 和性能浪费。**

---

## 2. 为什么直接降分辨率会出问题

同一 FOV 下，把渲染尺寸从 \(W,H\) 降到 \(W',H'\) 时：

\[
W' = \frac{W}{r}, \quad H' = \frac{H}{r}
\]

相机焦距也应等比缩小：

\[
f_x' = \frac{f_x}{r}, \quad f_y' = \frac{f_y}{r}
\]

3D Gaussian 投影到屏幕上的 2D 协方差大致按 \(f^2\) 缩放：

\[
\Sigma_{2D}' \approx \frac{\Sigma_{2D}}{r^2}
\]

因此低分辨率时：

- 很多原本覆盖多个像素的 Gaussian 变成亚像素。
- 直接按像素中心采样会导致 coverage 不足，表现为 erosion。
- 高频 SH 颜色在低分辨率下容易闪烁或产生摩尔纹。
- 大量极小 Gaussian 仍参与排序和混合，浪费性能。

原始 3DGS 没有训练时的采样率信息，也没有 `filter_3D`，所以不能像 Mip-Splatting 那样在 3D 空间约束最大频率。改进只能在**相机、屏幕空间、渲染策略**上做。

---

## 3. 方法一：正确做低分辨率相机重建

这是最低成本、也是必须先做对的一步。

### 3.1 不修改模型参数

以下参数保持不变：

- `xyz`
- `scale`
- `rotation`
- `opacity`
- `SH coefficients`

不要按分辨率比例缩放 Gaussian scale。

### 3.2 修改相机参数

低分辨率渲染时，只修改：

- `image_width`
- `image_height`
- `focal_x / focal_y`
- projection matrix
- tile grid
- 若使用 EWA / Mip filter，`subpixel_offset` 的形状

保持 FOV 不变：

\[
\tan \frac{\text{FOV}}{2} = \text{constant}
\]

于是：

\[
f_x' = \frac{W'}{2\tan(\text{FOV}_x/2)}
\]

\[
f_y' = \frac{H'}{2\tan(\text{FOV}_y/2)}
\]

### 3.3 本工程现状

`scene/cameras.py::Camera` 已经保存 `image_width / image_height / FoVx / FoVy`，并用 FOV 重建投影矩阵。

因此只要重建 `Camera`，即可自动得到正确的低分辨率相机，不需要手动改 Gaussian 参数。

---

## 4. 方法二：使用本工程已有的 3DGS EWA 抗锯齿

本仓库的 `submodules/diff-gaussian-rasterization` 已经内置了一个抗锯齿开关：

- `PipelineParams.antialiasing`
- `GaussianRasterizationSettings.antialiasing`
- CUDA 内部 `h_var = 0.3`

其思路是在 2D 屏幕空间做近似 EWA filter：

\[
\Sigma_{2D}^{aa}
=
\Sigma_{2D}
+
0.3 I
\]

并根据体积变化调整 opacity：

\[
\alpha'
=
\alpha
\sqrt{
\frac{|\Sigma_{2D}|}
{|\Sigma_{2D}+0.3I|}
}
\]

这**不需要任何 Mip-Splatting 独有模型格式**，只依赖原始 3DGS PLY。

### 4.1 优点

- 不改模型文件。
- 不需要重新训练。
- 直接缓解低分辨率下的 erosion 和 aliasing。
- 已在当前 rasterizer 中实现。

### 4.2 局限

- `0.3` 是固定常数，不是严格的一个像素 box filter。
- 对极低分辨率或极端视角，效果可能仍不如超采样。
- 训练和推理最好保持同一抗锯齿设置，否则分布会有差异。

### 4.3 当前工程缺口

`PipelineParams` 已有 `antialiasing` 字段，但 `gaussian_renderer/__init__.py::render` 构造 `GaussianRasterizationSettings` 时没有传入 `pipe.antialiasing`。

需要补一行：

```python
raster_settings = GaussianRasterizationSettings(
    image_height=int(viewpoint_camera.image_height),
    image_width=int(viewpoint_camera.image_width),
    tanfovx=tanfovx,
    tanfovy=tanfovy,
    bg=bg_color,
    scale_modifier=scaling_modifier,
    viewmatrix=viewpoint_camera.world_view_transform,
    projmatrix=viewpoint_camera.full_proj_transform,
    sh_degree=pc.active_sh_degree,
    campos=viewpoint_camera.camera_center,
    prefiltered=False,
    debug=pipe.debug,
    antialiasing=pipe.antialiasing,
)
```

补上后，`render.py --antialiasing` 才会真正生效。

---

## 5. 方法三：内部超采样后降采样

这是质量最稳的方法，也完全不依赖模型格式。

### 5.1 流程

1. 以目标低分辨率的 \(r\) 倍尺寸渲染：
   \[
   W_{ss} = rW', \quad H_{ss} = rH'
   \]
2. 得到高分辨率中间图。
3. 用 area / box filter 降采样到 \(W',H'\)。

例如目标 540p：

- 先渲染 1080p。
- 再做 \(2\times2\) 平均降采样。

### 5.2 优点

- 不需要修改模型。
- 不需要修改 rasterizer。
- 低通滤波效果稳定。
- 对 aliasing 和 subpixel erosion 的缓解比固定 EWA 常数更可控。

### 5.3 缺点

- 像素数增加 \(r^2\) 倍。
- 显存和渲染时间显著增加。
- 不适合实时低分辨率场景。

### 5.4 适用场景

- 离线评测。
- 数据集低分辨率基准。
- 对画质要求高于速度的渲染。

---

## 6. 方法四：屏幕空间 pixel footprint filter

如果愿意修改 CUDA rasterizer，可以把固定 `0.3` 改成更严格的像素 footprint。

对每个输出像素，近似用一个 box filter：

\[
\Sigma_{2D}^{pixel}
=
\Sigma_{2D}
+
\sigma_{pixel}^2 I
\]

一个像素 box filter 的方差约为：

\[
\sigma_{pixel}^2 = \frac{1}{12}
\]

如果使用近似 Gaussian，可取：

\[
\sigma_{pixel}^2 \approx 0.1
\]

同时调整 opacity：

\[
\alpha'
=
\alpha
\sqrt{
\frac{|\Sigma_{2D}|}
{|\Sigma_{2D}+\sigma_{pixel}^2I|}
}
\]

### 6.1 与 Mip-Splatting 的区别

这仍然是**屏幕空间 2D filter**，不需要：

- `filter_3D`
- fused PLY
- 训练阶段修改

因此符合“原始 3DGS 模型”的约束。

### 6.2 实现位置

需要修改：

- `submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`
- `submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu`
- 可选：把 `h_var` 从常数改为可配置参数

### 6.3 风险

- 需要改 CUDA。
- 反向梯度也要同步修改。
- 若只是做推理，可以暂时只改 forward；但训练一致性会受影响。

---

## 7. 方法五：降低 SH 阶数

原始 3DGS 的颜色由 SH 表示。低分辨率下，高阶 SH 可能引入高频视角依赖伪影。

可以在渲染时限制 active SH degree：

- 只用 DC
- 只用 degree 1
- 只用 degree 2

这不需要修改 PLY，只是运行时选择更少系数。

### 7.1 优点

- 实现简单。
- 减少视角依赖闪烁。
- 不改模型格式。

### 7.2 缺点

- 高光和细节会变弱。
- 不是严格的抗锯齿。
- 只适合作为辅助手段。

---

## 8. 方法六：低分辨率专用剔除 / LOD

低分辨率下，很多 Gaussian 的投影半径会小于一个像素，但仍参与排序和混合。

可以增加一个渲染时剔除规则：

```text
projected_radius < threshold
or
opacity * projected_area < threshold
```

只剔除对最终像素贡献极小的 Gaussian。

### 8.1 优点

- 提升低分辨率渲染速度。
- 不修改模型文件。
- 可按分辨率动态调整。

### 8.2 缺点

- 阈值需要调参。
- 剔除过多会加剧 erosion。
- 最好与抗锯齿或超采样配合使用。

---

## 9. 方法对比

| 方法 | 是否改模型 | 是否改 CUDA | 画质 | 速度 | 推荐度 |
| --- | --- | --- | --- | --- | --- |
| 正确相机降采样 | 否 | 否 | 基础正确 | 快 | 必做 |
| 3DGS EWA 抗锯齿 | 否 | 否，但需接线 | 中等 | 快 | 推荐 |
| 内部超采样后降采样 | 否 | 否 | 高 | 慢 | 离线推荐 |
| pixel footprint filter | 否 | 是 | 中高 | 快 | 进阶 |
| 降低 SH 阶数 | 否 | 否 | 中等 | 快 | 辅助 |
| 低分辨率剔除 / LOD | 否 | 可选 | 中等 | 快 | 性能优化 |

---

## 10. 推荐实施路径

### 10.1 第一步：最小改动

1. 修正相机降采样逻辑，保证 FOV 不变。
2. 把 `pipe.antialiasing` 传入 `GaussianRasterizationSettings`。
3. 使用：
   ```powershell
   python render.py --resolution 2 --antialiasing
   ```

这一步不需要模型格式变化。

### 10.2 第二步：离线高质量

如果画质仍不足：

1. 渲染 2 倍目标分辨率。
2. 用 area filter 降采样。
3. 与直接低分辨率渲染比较 PSNR / SSIM / LPIPS。

### 10.3 第三步：性能优化

如果速度不足：

1. 增加低分辨率专用 footprint culling。
2. 保持 opacity / scale 不变，只剔除贡献极小的 Gaussian。
3. 记录渲染时间和显存。

---

## 11. 验收标准

### 11.1 功能验收

- 原始 3DGS PLY 参数不变。
- 输出图像尺寸与目标分辨率一致。
- `--antialiasing` 能真实改变渲染结果。
- 低分辨率输出无 NaN / Inf。
- 不同分辨率输出不互相覆盖。

### 11.2 画质验收

- 直接低分辨率 + EWA 优于直接低分辨率无 EWA。
- 2 倍超采样降采样结果作为参考上限。
- PSNR / SSIM / LPIPS 不应显著劣于参考。

### 11.3 性能验收

- 渲染时间随像素数近似线性增长。
- 显存峰值随像素数近似线性增长。
- 剔除策略能减少参与排序的 Gaussian 数量，但画质损失可控。

---

## 12. 不建议的做法

| 做法 | 原因 |
| --- | --- |
| 把 Gaussian scale 按分辨率缩小 | 会改变模型几何，引入伪影 |
| 重新计算 `filter_3D` | 原始 3DGS PLY 没有该字段 |
| 转 fused PLY | 属于 Mip-Splatting 独有流程 |
| 只改 W/H，不改 focal / projection | 几何错位 |
| 低分辨率下盲目提高 opacity | 会导致整体变亮或过糊 |
| 只靠降 SH 阶数解决 aliasing | 不是严格抗锯齿 |

---

## 13. 结论

在不使用 Mip-Splatting 独有格式的前提下，最实用的路线是：

1. **先保证低分辨率相机重建正确。**
2. **接入当前 rasterizer 已有的 EWA antialiasing。**
3. **若画质仍不足，使用内部超采样后降采样。**
4. **若速度不足，再加低分辨率专用剔除或 LOD。**

这些方法都只依赖原始 3D Gaussian 模型，不需要修改训练产物格式。
