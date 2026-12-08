# VRS M3(逐像素档位)算法文档

更新日期:2026-11-11。配套代码:`vrs_rate_benchmark.py`(行号以当前 main-3 工作树为准);
测试:`tests/test_vrs_rate_benchmark.py`;数据来源:`vrs_test_report.md` 第三/四/五部分。

---

## 0. 简化概括(TL;DR)

**M3 = 每个(高斯 g, 覆盖像素 p)对独立选择一个 VRS 采样档位**(1x1 / 2x1 / 2x2 / 2x4 / 4x2 / 4x4),
判据直接约束**重建后的真实误差**而非局部变化的代理量,统计与渲染共用同一语义,保证"统计的
FS 次数"与"图像里实际发生的采样"严格一致。

核心公式只有一条:

```text
rate(p) = 最粗的 r,使得  |α(p) − α(anchor_r(p))| · w_c ≤ ε
```

其中 `anchor_r(p)` 是 p 所在相位锚定粗块的锚点像素(值取一次、广播全块),`w_c` 是最坏背景
对比度权重。流程五步:

```text
算 α  →  逐像素选档(锚点判据)  →  三道修正(归一化 / 重验证 / 角点校验)
      →  重建(锚点一次求值 + 块内广播)  →  标准前向 alpha 合成
```

统计口径:每个档位 (r_x, r_y) 像素折算 `1/(r_x·r_y)` 次 FS 求值,节省率
`= 1 − Σ vrs_samples / Σ full_pixels`。

实测结果(Garden 视图 92):**ε=0.01 → FS 剔除率 78.9%,PSNR 42.17 dB**,比 uniform
(47.7%)和 M2(50.5%)多节省约 31 个百分点。

一句话:**档位判据必须约束"重建实际误差"(锚点值差),不能只用局部梯度代理——这是 M3 从
"不可用"变为"最优方案"的唯一关键修正。**

---

## 1. 背景与问题定义

### 1.1 硬件 VRS 语义(本基准模拟的目标)

硬件可变速率着色中,一个 `r_x × r_y` 的粗采样块只做**一次** fragment shader 求值(取块内
一个代表像素的值),广播到块内全部 `r_x·r_y` 个像素;FS 线程按求值次数计。本基准不追求软件
像素优化(α 本可逐像素全量计算),而是模拟这套硬件语义,统计"若硬件支持逐图元 shading
rate,3DGS 能省多少 FS 求值,同时图像与全采样 golden 差异保持在 PSNR>40 以内"。

### 1.2 uniform 的局限与 M3 的动机

uniform 方案(每个高斯一个档位)由高斯内**最坏像素**决定整体档位:中心平坦区和低 α 尾部
被迫跟随边界所需的细档。M3 允许**高斯内部逐像素混合档位**——平坦区粗采样、仅边界细采样,
同质量下节省率应显著更高。代价是档位判据必须逐像素可靠,否则误差在高斯重叠合成中失控
(这正是 M3 曾经翻车的地方,见 §3.4)。

### 1.3 逐图元(非屏幕对齐)粗网格

M3 的粗采样网格**以图元为粒度锚定**:每个高斯自己的粗网格相位 = 该高斯投影中心对 rate 取
模,不做屏幕 block 对齐与截断。语义上对应"逐图元 shading rate":同档位但中心相位不同的
高斯各自独立采样。FS 计数因此是面积口径 `Σ_p 1/(r_x(p)·r_y(p))`,不受屏幕块切分影响。

---

## 2. 记号与前提

### 2.1 逐像素 α

对高斯 g(投影中心 μ∈ℝ²、conic_opacity (q_xx, q_xy, q_yy, o))与像素 p:

```text
α(p) = o · exp( −½(q_xx·dx² + q_yy·dy²) − q_xy·dx·dy ),   d = p − μ
α = clamp(α, max=0.99)      (与 golden 路径一致,避免 α=1 完全遮挡后方)
```

support(参与统计/重建的像素):`α ≥ 1/255` 且像素在图像内(`ALPHA_THRESHOLD`,
`vrs_rate_benchmark.py:35`)。实现:`alpha_for_points`(`vrs_rate_benchmark.py:277`)。

### 2.2 档位集合

```text
RATE_NAMES = (1x1, 1x2, 2x1, 2x2, 2x4, 4x2, 4x4)      # vrs_rate_benchmark.py:39
```

1x4 / 4x1 不在支持集合中,由归一化保守映射到 1x2 / 2x1(见 §4 步骤 2)。

### 2.3 最坏背景对比度权重 w_c

```text
w_c = max(Σc, 3 − Σc) / 3        (c 逐通道 clamp 到 [0,1],对高斯取一次标量)
```

**为什么必须加权**:高斯合成中 `pixel += α·c` 且 `T ← T·(1−α)`,α 出现误差 Δα 时可见的
颜色误差 ≈ `Δα · |c − background|`。背景渲染时未知,按最坏情况取 c 到纯黑/纯白的平均逐通道
距离:纯黑/纯白高斯 w_c=1(α 误差 100% 可见,必须细采样),中灰 w_c=0.5。

关键反直觉点:**黑色高斯自身不贡献颜色,但它的 α 控制后方全部内容的透射率**。不加权时黑高
斯平坦尾部被判粗档,锚点 α 误差直接改变透射率,把背后亮色内容透出来——这是 uniform 方案曾
经的 ~38dB 质量地板成因(详见 `vrs_test_report.md` §2.2),对 M3 同样致命。ε 的语义因此统一
为"最坏情况下可见颜色变化的上界",且 M3 与 uniform/M2 共用同一权重公式,保证跨方案可比。

代码:`vrs_rate_benchmark.py:387-388`(metrics 路径)与 `:725-726`(渲染路径,两处一致)。

---

## 3. 锚点感知判据(核心)

### 3.1 锚点与相位网格

对高斯 g 与候选 rate r(x 方向为例,y 对称):

```text
anchor_x = round(μ_x)                       # 高斯投影中心取整(逐高斯一次)
phase_x  = anchor_x mod r                   # 粗网格相位,锚在自身中心上
block(p) = (p_x + phase_x) // r             # p 所属粗块编号
anchor_r(p)_x = clamp(block·r − phase_x, 0, W−1)   # 块左上角像素 = 锚点
```

锚点像素**裁剪到图像内**,保证离屏中心的高斯也能取到合法锚点。

### 3.2 主判据

```text
rate(p) = 最粗的 r ∈ {1,2,4},使得 err_r(p) = |α(p) − α(anchor_r(p))| · w_c ≤ ε
```

即:先假设 1x1;对每个候选 r,若"把锚点值复制给 p"的加权误差不超过 ε,就升到 r;保留通过
的最粗档。x/y 两方向**独立**判,得到 (r_x(p), r_y(p)) 对。

这不是代理量——`anchor_aware_rates`(`vrs_rate_benchmark.py:537`)对每个候选 r 显式算出
锚点列/行并用 `torch.gather` 取锚点 α,直接评估重建将产生的误差。

### 3.3 逐方向 → 二维的缝隙

x 方向检查锚点列、y 方向检查锚点行,但二维重建复制的是**角点锚 (ax, ay)**(§6.1)——方向
检查不覆盖对角。斜向小高斯可以双方向都通过而角点值完全不同,由此需要角点校验(§4 步骤 4)。

### 3.4 为什么必须锚点感知(历史教训:39.78 dB 地板)

M3 最初用"局部邻域一步差"判据 `D(p) = max(|α(p±e)−α(p)|)·w_c ≤ ε`。实测 PSNR 饱和在
39.78 dB,ε 缩小 2000 倍也无效(ε=1e-5 → 节省率仅 0.07%)。定位过程(`vrs_test_report.md`
§13)分三步:

1. 误差图显示**孤立单像素大错**(max 1.26,邻域精确为 0)——不是平滑累积,推翻"重叠层
   数累积"假说;
2. 含粗档像素的 1971 个高斯单独合成 81.9 dB——排除大高斯内部问题;
3. 元凶是**亚像素高斯**(σ≈0.5px,opacity≈0.999):其尾部像素自身 α≈0、邻域一步差
   D≈0 → 判 4x4"平坦";但相位锚定块的锚点在 3px 外、落在高斯核心 α=0.69 上,**尾部像素
   继承核心值**,误差经透射率放大到全图。

结论:局部一步差只约束"自己旁边一步",完全不约束 `|α(p) − α(anchor)|`——对大高斯无害
(邻域差小 ⇒ 锚点差也小),对亚像素高斯灾难。锚点判据直接约束重建实际误差,天然免疫。

---

## 4. 完整算法流程(逐像素选档)

`anchor_aware_rates`(`vrs_rate_benchmark.py:537-604`),输入 α[n,H,W](support 掩码后)、
anchor_x/y[n]、weight w_c[n,1]、ε;输出 rate_x/r_y[n,H,W]。配合渲染路径的前后处理
(`composite_tile` interior 分支,`vrs_rate_benchmark.py:716-741`)。

```python
# 步骤 0  预处理(渲染路径)
alpha = alpha_for_points(ids, ...)                    # 逐像素 α
support = (alpha >= ALPHA_THRESHOLD) & valid_pixel
alpha = where(support, alpha, 0)                      # 与 golden 一致的剔除
w_c = max(Σc, 3−Σc)/3  (clamp c)
anchor = round(μ)                                     # 逐高斯一次

# 步骤 1  主判据扫描(x 方向示例;y 对称)
rate_x = ones;  err_x = {}
for r in (2, 4):
    phase   = anchor_x mod r
    block   = (x + phase) // r
    a_col   = clamp(block·r − phase, 0, W−1)          # 锚点列
    err_x[r] = |α − α[:, :, a_col]| · w_c             # torch.gather 取锚点值
    rate_x   = where(err_x[r] <= ε, r, rate_x)        # 保留通过的最粗 r

# 步骤 2  归一化:不支持 1x4 / 4x1
(1,4) → (1,2);  (4,1) → (2,1)                        # normalize_rate_pair

# 步骤 3  重验证(误差非单调!)
for r in (2, 4):
    rate_x = where((rate_x == r) & (err_x[r] > ε, 1, rate_x)

# 步骤 4  角点校验(二维缝隙,§3.3)
for (rx, ry) in (2,4)×(2,4):
    corner = α[anchor_row(ry), anchor_col(rx)]        # 重建实际复制的 2D 角点
    bad = (rate_x==rx) & (rate_y==ry) & (|α−corner|·w_c > ε)
    rate_y = where(bad, 1, rate_y)                    # 降为 (rx, 1):只用 x 锚

# 步骤 5  高 α 回退(可选护栏)
where(α > vrs_alpha_limit, 1, rate)                   # 默认 limit=1.0 即关闭
```

各步骤的"为什么":

| 步骤 | 动机 |
|---|---|
| 1 主判据 | 直接约束重建误差(§3.4),对亚像素高斯免疫 |
| 2 归一化 | 档位集合不含 1x4/4x1;保守取细(2x)而非取 1x1,保住收益 |
| 3 重验证 | **误差非单调**:归一化降档后锚点网格相位改变,新锚点的误差可能反而超界——必须在最终档位上重验,超界直接回落 1x1 |
| 4 角点 | 方向检查的二维对角漏洞;降 ry 保留 x 方向收益(对 (rx,1) 重建只用 x 锚) |
| 5 护栏 | `--vrs_alpha_limit` 强制近不透明高斯回 1x1(高 α 处透射率对误差最敏感);默认关闭 |

验证:100 组随机化暴力逐像素对比(含离屏中心、混合档位、clamp/阈值),任何粗档像素的重建
误差 ≤ ε(混合方向对 ≤ 2ε),0 违规(`vrs_test_report.md` §14)。

---

## 5. 像素数量统计

统计在 `compute_tile_metrics`(`vrs_rate_benchmark.py:332-447`,M3 部分在 `:399-430`),
**与渲染用同一套逐像素档位**(同锚点判据,`:403-405`)——这是"统计样本数 = 重建语义"的
保证(代码注释 `:399-400` 明确强调)。

| 统计量 | 实现 | 含义 |
|---|---|---|
| `full_count[g]` | `:416` 对 support 内像素 `scatter_add_` 计数 | 高斯 g 的覆盖像素数 `\|P_g\|` |
| `rate_histogram[g][k]` | `:417-420` 索引 `g·7 + rate_index` 累加 | g 内部各档位的像素分布(诊断量) |
| `pixel_sample_count[g]` | `:424-427` `1/(r_x·r_y)` 加权 `scatter_add_` | **VRS 采样数** = g 的 FS 求值次数 |

汇总口径(`run_view`,`vrs_rate_benchmark.py:1017`):

```text
FS 求值总数   = Σ_g pixel_sample_count[g]   = Σ_g Σ_{p∈P_g} 1/(r_x(p)·r_y(p))
full 总数     = Σ_g full_count[g]
pixel_saving  = 1 − FS 求值总数 / full 总数
```

两个口径说明:

- **面积口径**(上表):像素按 `1/(r_x·r_y)` 折算,与硬件"每粗块一次求值"语义一致,是
  主表口径。单高斯图示中"实际绘制的不重叠方块数"是另一口径(边界块各计一次),数值略低,
  对照见 `README.md` §3。
- 每高斯的 `vrs_sample_count`、`pixel_saving`、7 档直方图分数写入 `per_gaussian.csv`
  (`_scheme_rows`,`vrs_rate_benchmark.py:806-860`,M3 行的 `rate_name` 标 "per-pixel")。

---

## 6. 图像绘制(重建与合成)

### 6.1 分组重建:`apply_pixel_rate_map`(`vrs_rate_benchmark.py:481-513`)

逐像素档位不能直接重建——每个像素的 (档位, 相位) 组合决定它属于哪个粗块。做法:

```text
key(p) = r_x·1000 + r_y·100 + phase_x·10 + phase_y      # 编码 (rx, ry, phx, phy)
```

对每个 unique key(1x1 即 key=1100 跳过,保持原值):取包含该 key 的高斯子集,调用
`reconstruct_vrs_alpha_primitive` 重建,然后 `alpha_vrs[sel] = reconstructed[sel]` 写回
——同一 (档位, 相位) 组的像素共享一次重建计算。

### 6.2 锚点广播:`reconstruct_vrs_alpha_primitive`(`vrs_rate_benchmark.py:459-478`)

```text
对 p:取 (anchor_x(block), anchor_y(block)) 处的 α 一次,赋给 p          # numpy 式 gather
```

这是**硬件 FS 线程模型的精确模拟**:一次 fragment-shader invocation 在块锚点求值,着色
`r_x·r_y` 个像素。不做能量守恒的块均值(块均值每像素都要算,省不了线程,不符合硬件语义)。

### 6.3 后处理(strict / soft)

- `clamp(α_vrs, max=0.99)`:与 golden 一致,避免重建 α=1 完全遮挡后方;
- `--coarse_coverage strict`(默认):重建后低于 `ALPHA_THRESHOLD`(1/255)的粗样本清零,
  模拟真实剔除行为;`soft` 保留原始锚点 α。消融实测差异 <0.05 dB,非误差主因。

### 6.4 前向合成(`composite_tile` 主体,`vrs_rate_benchmark.py:766-795`)

VRS 重建后的 α 进入**标准**逐 tile 前向合成:按深度排序、1024 一批(`POINT_CHUNK`)处理
tile 内高斯;`weight = T_before · α` 累加颜色 `C += c·weight`;透射率 `T ← T·(1−α)` 随
**重建后的 α** 演化(与真实 VRS 渲染一致,误差会随后方透射率传播);早停阈值
`EARLY_STOP_T = 1e-4`。最终 `image = C + background · T`。

### 6.5 质量守卫与输出

- `--min_psnr`(默认 40):该视图 VRS 图 PSNR 低于阈值时**整图回退 golden**、样本数记
  full(`vrs_rate_benchmark.py:995-999`)。M3 最终数据(42.17 dB)未触发守卫;
- 输出:`save_preview`(`:1087`)保存 golden + VRS 对比图(`docs/vrs/images/
  garden92_interior_eps0.01.png`)及 ×10 放大差分图;逐视图/逐高斯 CSV + results JSON。

### 6.6 参考实现校验

golden 路径(Python 复现合成)与 CUDA 光栅化 MSE 9.6e-13,逐位一致;M3 重建
`apply_pixel_rate_map` 经 100 组随机化暴力对比完全一致——**M3 的 PSNR 数字是重建语义的
真实度量,不含实现噪声**。

---

## 7. 复杂度与运行效率

- 判据为 O(候选档位 × 像素) 的张量化实现:x/y 各扫 r∈{2,4},加角点校验 2×2,共约
  8 次 [n,H,W] gather + 比较;
- Python 模拟层单视图耗时:M3 138.6 s(uniform 86.9 / M2 109.4,含 metrics 23.2、
  golden 5.2,合计约 6 分钟)——这是**参考实现的成本**,不是 VRS 的实际加速;模拟的意义
  在于给出硬件收益上界的可靠数字;
- 显存:修复 autograd 滞留问题后(颜色 detach、逐 tile no_grad、定期 empty_cache),
  全流程 reserved 峰值 0.39 GB。

---

## 8. 实测数据与对比

### 8.1 ε 扫描(Garden 视图 92,锚点感知 M3,`vrs_test_report.md` §15)

| ε | 剔除率(FS 线程节省) | PSNR | SSIM |
|---:|---:|---:|---:|
| 0.02 | 84.15% | 37.11 dB | 0.9847 |
| **0.01** | **78.86%** | **42.17 dB** | **0.9951** |
| 0.005 | 72.57% | 49.94 dB | 0.9989 |
| 0.002 | 64.00% | 61.95 dB | 0.9999 |
| 0.001 | 58.79% | 65.72 dB | 1.0000 |
| 0.0005 | 54.93% | 67.01 dB | 1.0000 |

PSNR>40 的阈值 ε≈0.01(交叉点约 0.012,对应剔除率约 80%)。PSNR 随 ε 缩小单调上升,
无旧判据的饱和地板——判据健康的标志。

### 8.2 三方案最终对比(PSNR>40 约束下,同视图)

| 方案 | ε | 剔除率 | PSNR | 档位粒度 |
|---|---:|---:|---:|---|
| uniform(M1) | 0.05 | 47.7% | 41.55 dB | 每高斯 1 档 |
| M2(马氏三分区) | 0.05 | 50.5% | 41.08 dB | 每高斯 ≤3 档 |
| **M3(逐像素)** | **0.01** | **78.9%** | **42.17 dB** | 逐像素 |

M3 比单档位多节省 ~31pp:高斯内部平坦区(中心/远尾)得以真正用上粗档,不再被边界最坏
像素拖累。注意 M3 的阈值 ε 更小(0.01 vs 0.05)——两方案 ε 语义相同(加权可见变化上界),
但 M3 的逐像素判据在同一 ε 下天然更激进,需更小的 ε 压住逐像素累积误差。

### 8.3 单高斯图示(σx=7, σy=4.5, opacity=0.85, ε=0.15)

M3 混合档位 2x1 / 4x2 / 4x4,采样方块数 73/1061 = 93.1% 节省(uniform 同设置 75.0%、
M2 85.2%);图见 `images/single_gaussian_vrs_blocks.png` 与 PPT 第 2 页。

---

## 9. 方法论要点

逐高斯确定性档位判据的三条通用陷阱(M3 踩遍后修复,对任何 VRS-for-3DGS 方案适用):

1. **颜色权重必须按最坏背景对比度**(黑/白高斯控制透射率,`w_c = max(Σc, 3−Σc)/3`);
2. **判据必须约束重建实际误差**(锚点值差),不能只用局部变化代理——单步差 D 小 ≠ 复制
   误差小,亚像素高斯是反例;
3. **二维重建必须校验角点**——方向检查存在对角漏洞。

以及两条工程要点:

4. 误差非单调 ⇒ 任何降档/归一化后必须在最终档位**重验证**;
5. 统计与重建必须**共用同一判据与同一锚定语义**(相位 = 图元中心 mod rate),否则节省率
   数字与图像质量脱钩。

局限:单视图(garden 92)、Python 模拟(非硬件实测)、多高斯同像素档位冲突未做屏幕 mask
合并(M2b 消融待做)、formula 闭式路径未跑 M3。

---

## 10. 代码索引

| 函数/常量 | 位置 | 职责 |
|---|---|---|
| `ALPHA_THRESHOLD` / `RATE_NAMES` | `vrs_rate_benchmark.py:35` / `:39` | support 阈值 / 档位集合 |
| `alpha_for_points` | `:277` | 逐像素 α(conic 指数式,clamp 0.99) |
| `normalize_rate_pair` | `:300` | 1x4/4x1 → 1x2/2x1 保守归一 |
| `compute_tile_metrics` | `:332`(M3 统计 `:399-430`) | full_count / 直方图 / 逐像素 FS 计数 |
| `reconstruct_vrs_alpha_primitive` | `:459` | 锚点一次求值 + 块内广播(硬件线程模型) |
| `apply_pixel_rate_map` | `:481` | 按 (档位, 相位) 分组重建 M3 档位图 |
| `anchor_aware_rates` | `:537` | **核心判据**:主扫描 + 重验证 + 角点校验 |
| `composite_tile`(interior 分支) | `:653`(`:716-741`) | 渲染:选档 → 重建 → 前向合成 |
| `image_metrics` / 质量守卫 | `:798` / `:995-999` | PSNR/SSIM 与 min_psnr 回退 |
| `_scheme_rows` | `:806` | per_gaussian.csv 输出行(M3 标 "per-pixel") |
| `run_view` | `:863` | 视图级编排与汇总统计 |
| `save_preview` | `:1087` | 对比图输出 |
