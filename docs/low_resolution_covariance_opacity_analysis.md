# 原始 3DGS 低分辨率协方差与 opacity 调整原理

## 1. 问题定义

目标是让一次低分辨率渲染尽量接近如下参考结果：

1. 先用同一 FOV 渲染高分辨率图像。
2. 将 r × r 个高分辨率像素做 area average，得到一个低分辨率像素。

公式：

```text
I_L(i, j) =
    average(
        I_H(r*i + u, r*j + v)
        for u = 0, 1, ..., r-1
        for v = 0, 1, ..., r-1
    )
```

本方案只涉及原始 3DGS 模型，不使用：

- `filter_3D`
- fused PLY
- Mip-Splatting 专用训练流程
- 模型参数重训练

需要调整的是**每个 Gaussian 投影到屏幕后的 2D 协方差与 opacity**，不是 3D Gaussian 本身。

---

## 2. 不要手动缩放 3D Gaussian

设：

- 低分辨率焦距为 `f_L`
- 高分辨率焦距为 `f_H`
- 高分辨率尺寸是低分辨率的 `r` 倍

同一 FOV 下：

```text
f_H = r * f_L
```

3D Gaussian 投影协方差近似为：

```text
Sigma_H = J_H * Sigma_3 * J_H^T

Sigma_L = J_L * Sigma_3 * J_L^T
```

因为 `J_H ≈ r * J_L`，所以：

```text
Sigma_H ≈ r² * Sigma_L
```

因此：

- 3D `scale / rotation / covariance` 不变。
- 低分辨率下投影协方差在**像素单位**中自然缩小。
- 不应该把 Gaussian 的 3D scale 除以 `r`。
- 不应该把投影协方差手动乘以 `r²`。

正确流程：

```text
按低分辨率相机自然投影得到 Sigma_L
        ↓
加入低分辨率像素 footprint
        ↓
根据协方差行列式调整 opacity
```

---

## 3. 理想低分辨率响应是像素面积积分

对一个投影后协方差为 `Sigma` 的 Gaussian，低分辨率像素 `p` 的理想响应不是像素中心采样，而是：

```text
a_L(p) =
    alpha / A
    * integral over u in A_p of:
        exp(
            -1/2
            * (u - p)^T
            * inverse(Sigma)
            * (u - p)
        )
      du
```

其中：

- `A_p` 是该低分辨率像素覆盖的屏幕面积。
- `A` 是 `A_p` 的面积。
- `alpha` 是原始 opacity。
- `u` 是像素内的连续坐标。

这等价于把高分辨率图像做 area downsample。

但这个积分结果不是 Gaussian。因此，如果只用“修改协方差 + 修改 opacity”，只能得到 Gaussian 近似，不可能对所有重叠 Gaussian 都严格等于高分辨率渲染后降采样。

---

## 4. 协方差的矩匹配调整

一个像素内的均匀 box footprint 为：

```text
x, y ~ Uniform[-1/2, 1/2]
```

它的方差为：

```text
Var(x) = Var(y) = 1/12
```

写成矩阵：

```text
F = [[1/12, 0],
     [0,     1/12]]
```

两个 Gaussian 卷积时，协方差相加。因此低分辨率下的矩匹配近似为：

```text
Sigma_L* = Sigma_L + F
```

如果像素不是单位正方形，则应使用实际坐标单位：

```text
F = [[dx² / 12, 0],
     [0,         dy² / 12]]
```

其中：

- `dx` 是一个低分辨率像素在协方差所用坐标单位下的宽度。
- `dy` 是一个低分辨率像素在协方差所用坐标单位下的高度。

### 4.1 像素坐标单位

若协方差使用像素单位，且像素为正方形：

```text
F = (1/12) * I
```

若协方差使用 NDC 单位，并假设：

```text
x_pix = (W / 2) * x_ndc
y_pix = (H / 2) * y_ndc
```

则：

```text
F_ndc = [[4 / (12 * W²), 0],
         [0,              4 / (12 * H²)]]
```

若使用物理传感器单位：

```text
F_physical = [[dx² / 12, 0],
              [0,        dy² / 12]]
```

关键规则是：

```text
pixel footprint 的单位和 2D covariance 的单位必须一致
```

---

## 5. opacity 的能量守恒调整

3DGS 屏幕空间 splat 可写成：

```text
g(x) =
    alpha
    * exp(
        -1/2
        * (x - mu)^T
        * inverse(Sigma)
        * (x - mu)
      )
```

其二维积分能量为：

```text
integral of g(x) dx =
    alpha * 2π * sqrt(det(Sigma))
```

如果把协方差从 `Sigma` 扩大为：

```text
Sigma* = Sigma + F
```

但保持 `alpha` 不变，则积分能量会变为：

```text
alpha * 2π * sqrt(det(Sigma + F))
```

因为 `det(Sigma + F) > det(Sigma)`，画面会整体变亮、变糊。

因此应调整 opacity：

```text
alpha* =
    alpha
    * sqrt(
        det(Sigma) / det(Sigma + F)
      )
```

调整后满足：

```text
alpha* * 2π * sqrt(det(Sigma + F))
=
alpha * 2π * sqrt(det(Sigma))
```

这就是低分辨率近似中常用的能量守恒 opacity 补偿。

---

## 6. 推荐公式汇总

对理想的高分辨率渲染后 area downsample，一次低分辨率渲染的推荐近似为：

```text
Sigma_L* = Sigma_L + (1/12) * I
```

```text
alpha_L* =
    alpha_L
    * sqrt(
        det(Sigma_L)
        / det(Sigma_L + (1/12) * I)
      )
```

其中：

- `Sigma_L` 是按低分辨率相机自然投影得到的原始 2D 协方差。
- 不手动缩放 3D Gaussian。
- 不修改 SH。
- 不修改深度顺序。
- 不使用 `filter_3D`。

---

## 7. 当前 3DGS rasterizer 的实际情况

当前工程的 CUDA 源码中存在：

```cpp
constexpr float h_var = 0.3f;
cov.x += h_var;
cov.z += h_var;
```

并且：

```cpp
if (antialiasing)
    h_convolution_scaling =
        sqrt(det_cov / det_cov_plus_h_cov);
```

需要注意两点。

### 7.1 covariance 总是加 0.3

从源码看：

```text
cov.x += 0.3
cov.z += 0.3
```

是无条件执行的。

`antialiasing` 开关控制的是 opacity 补偿：

```text
alpha_aa =
    alpha
    * sqrt(
        det(Sigma)
        / det(Sigma + 0.3 * I)
      )
```

也就是说，当前开关并不是“是否加 2D filter”，而是“是否做对应的 opacity 归一化”。

### 7.2 0.3 与 box footprint 的关系

严格单位像素 box 的方差是：

```text
1/12 ≈ 0.0833
```

而当前代码使用：

```text
0.3
```

因此当前实现比严格 box footprint 更宽。它更像工程上的固定 EWA 低通滤波，而不是严格的面积平均。

如果目标是尽量接近“高分辨率渲染后 area downsample”，则更原理化的 footprint 方差应为：

```text
F = (1/12) * I
```

而不是固定 `0.3 * I`。

---

## 8. 如果参考高分辨率图也使用当前 rasterizer

如果高分辨率参考图本身也使用当前 CUDA rasterizer，则要考虑高分辨率渲染中已经加入的 `0.3`。

设降采样倍率为 `r`。高分辨率渲染中：

```text
Sigma_H_filtered = Sigma_H + 0.3 * I
```

换回低分辨率像素单位：

```text
Sigma_H_filtered / r²
=
Sigma_L + (0.3 / r²) * I
```

再做 area downsample，还要加低分辨率像素 box：

```text
F_L = (1/12) * I
```

所以一次低分辨率渲染若要近似“当前高分辨率 rasterizer 输出再降采样”，协方差应为：

```text
Sigma_L* =
    Sigma_L
    + (0.3 / r²) * I
    + (1/12) * I
```

合并为：

```text
Sigma_L* =
    Sigma_L
    + (0.3 / r² + 1/12) * I
```

opacity 补偿取决于高分辨率参考是否启用了 `antialiasing`。

### 8.1 高分辨率参考启用 antialiasing

高分辨率端已经做了：

```text
alpha_H_aa =
    alpha
    * sqrt(
        det(Sigma_H)
        / det(Sigma_H + 0.3 * I)
      )
```

换算到低分辨率后，再补 box footprint，可化简为：

```text
alpha_L* =
    alpha
    * sqrt(
        det(Sigma_L)
        / det(
            Sigma_L
            + (0.3 / r² + 1/12) * I
        )
      )
```

### 8.2 高分辨率参考未启用 antialiasing

高分辨率端已经加了 `0.3`，但没有做 opacity 补偿。此时低分辨率只应补偿新增的 box footprint：

```text
alpha_L* =
    alpha
    * sqrt(
        det(
            Sigma_L + (0.3 / r²) * I
        )
        / det(
            Sigma_L
            + (0.3 / r² + 1/12) * I
        )
      )
```

这比从原始 `Sigma_L` 直接补偿更准确，因为高分辨率参考本身已经带着未补偿的 `0.3` 滤波。

---

## 9. 为什么 opacity 使用行列式平方根

高斯能量正比于：

```text
sqrt(det(Sigma))
```

协方差从 `Sigma` 变成 `Sigma + F` 后，能量变化因子是：

```text
sqrt(det(Sigma + F)) / sqrt(det(Sigma))
```

要恢复原能量，opacity 需要乘其倒数：

```text
sqrt(
    det(Sigma) / det(Sigma + F)
)
```

这不是随意调亮或调暗，而是为了让扩大后的 Gaussian 保持原来的投影积分能量。

---

## 10. 精度边界

这套公式在以下情况下是较好的近似：

- 单个 Gaussian 或弱重叠 Gaussian。
- 投影近似线性区域。
- 深度排序稳定。
- 像素 footprint 接近 box。
- 不考虑 `alpha < 1/255` 截断和 `alpha < 0.99` clamp。

它不能严格等价于高分辨率渲染后降采样。

原因之一是 alpha blending 非线性：

```text
C =
    sum_i(
        c_i * alpha_i
        * product_{j < i}(1 - alpha_j)
    )
```

因此：

```text
Downsample(Blend(alpha_i))
不等于
Blend(Downsample(alpha_i))
```

更具体地说：

1. 高分辨率图像的降采样是对**最终合成结果**求平均。
2. 低分辨率一次渲染是对**每个 Gaussian 的 alpha** 先近似积分，再按深度合成。
3. 这两个操作的顺序不同，而 alpha blending 非线性，所以不能严格交换。

因此，“最接近高分辨率”的严格上限仍是：

```text
高分辨率渲染 → area downsample
```

协方差加 footprint 与 opacity 归一化是一次低分辨率渲染内的原理性近似。

---

## 11. 结论

对原始 3D Gaussian 模型，低分辨率渲染的原理性调整是：

1. 保持 3D Gaussian 参数不变。
2. 按低分辨率相机自然计算投影协方差 `Sigma_L`。
3. 把低分辨率像素 footprint 加到 2D 协方差：

   ```text
   Sigma_L* = Sigma_L + (1/12) * I
   ```

4. 按行列式比例降低 opacity：

   ```text
   alpha_L* =
       alpha_L
       * sqrt(
           det(Sigma_L)
           / det(Sigma_L + (1/12) * I)
         )
   ```

5. 如果参考高分辨率图也使用当前 rasterizer，则需要把其已有 `0.3` 滤波按 `1 / r²` 折算到低分辨率单位，再加上 `1/12` box footprint。

这套方法不依赖 Mip-Splatting 格式，也不改变训练好的原始 3DGS PLY。
