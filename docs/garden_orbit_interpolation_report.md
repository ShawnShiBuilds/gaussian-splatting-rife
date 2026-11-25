# garden 3DGS 纯 RGB 插帧实验报告

## 1. 实验目标

验证在 **不使用深度图、不使用 motion vector** 的情况下，能否用纯 RGB 前后两帧对 3DGS 环绕序列做可用插帧，并与实际渲染的中间帧比较数值与视觉质量。

实验对象：

```text
gaussian-splatting/output/garden_images2_30k/point_cloud/iteration_30000/point_cloud.ply
```

## 2. 数据与渲染

- 场景：`garden_images2_30k`
- 模型：`point_cloud.ply`
- 相机轨迹：绕中心物体匀速环绕
- 帧数：33
- 分辨率：960 × 624
- 起始角度：0°
- 每帧角度间隔：2.5°
- 半径：4.0
- 相机高度：1.1
- 中心：`(0.02, 0.4, 0.03)`
- FoV：1.40 rad

渲染命令：

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe render_orbit_sequence.py `
  --model_path output\garden_images2_30k `
  --iteration 30000 `
  --output analysis_outputs\garden_orbit_interpolation\frames `
  --frame_count 33 `
  --start_yaw 0 `
  --yaw_step 2.5 `
  --width 960 `
  --height 624 `
  --radius 4 `
  --camera_height 1.1 `
  --center 0.02 0.4 0.03 `
  --fovy 1.4
```

输出：

```text
analysis_outputs/garden_orbit_interpolation/frames
```

## 3. 纯 RGB 插帧方案

测试三种方案：

1. **linear**：前后两帧 0.5/0.5 线性混合。
2. **flow**：OpenCV DIS 光流 + 双向 warp + 中间帧融合。
3. **learned_unet**：本地训练的轻量 U-Net，仅输入前后两帧 RGB，输出中间帧。

说明：

- 三种方案都 **不使用 depth、不使用 motion vector、不使用 3DGS 内部几何**。
- `learned_unet` 是 scene-adapted 模型，在该 3DGS 环绕序列上训练，不能视为通用视频插帧模型。
- 由于当前网络无法下载 RIFE / FILM / AMT 等预训练模型，本实验用本地可实现的三种纯 RGB 方法替代。

评估命令：

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe evaluate_rgb_interpolation.py `
  --frames_dir analysis_outputs\garden_orbit_interpolation\frames `
  --output_dir analysis_outputs\garden_orbit_interpolation\pure_rgb `
  --epochs 40
```

输出：

```text
analysis_outputs/garden_orbit_interpolation/pure_rgb
```

## 4. 测试间隔

选取三组帧间隔：

| gap | 实际角度间隔 | 测试帧对 |
|---:|---:|---|
| 2 | 5° | 0-2, 8-10, 16-18, 24-26 |
| 4 | 10° | 0-4, 8-12, 16-20, 24-28 |
| 8 | 20° | 0-8, 8-16, 16-24, 24-32 |

每组使用实际渲染的中间帧作为 GT。

## 5. 数值结果

### 5.1 总体平均

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| linear | 18.358 | 0.6046 | 0.2422 |
| flow | 18.794 | 0.6405 | 0.2588 |
| learned_unet | 19.659 | 0.6409 | 0.3210 |

### 5.2 按间隔

#### gap=2

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| linear | 20.094 | 0.6329 | 0.1672 |
| flow | 20.914 | 0.7172 | 0.1853 |
| learned_unet | 20.759 | 0.6585 | 0.2802 |

#### gap=4

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| linear | 18.092 | 0.6025 | 0.2407 |
| flow | 18.803 | 0.6357 | 0.2521 |
| learned_unet | 19.803 | 0.6422 | 0.3214 |

#### gap=8

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| linear | 16.889 | 0.5783 | 0.3187 |
| flow | 16.665 | 0.5688 | 0.3390 |
| learned_unet | 18.414 | 0.6221 | 0.3615 |

## 6. 视觉审计

视觉审计脚本：

```powershell
D:\AIProject\envs\gaussian_splatting\python.exe visual_quality_audit.py
```

输出：

```text
analysis_outputs/garden_orbit_interpolation/visual_audit
```

包含：

- `visual_audit.csv`
- `summary.json`
- 每个插帧结果的 GT / 插帧 / 误差热力图三联图
- `pure_rgb/summary_sheet.png`：GT、linear、flow、learned_unet 汇总对比图

### 视觉指标摘要

| 方法 | MAE ↓ | dark ratio | edge density | edge IoU ↑ |
|---|---:|---:|---:|---:|
| linear | 0.0638 | 0.5086 | 0.3855 | 0.1104 |
| flow | 0.0625 | 0.4967 | 0.3872 | 0.1153 |
| learned_unet | 0.0526 | 0.5390 | 0.3525 | 0.0734 |

### 质量判断

1. **learned_unet**
   - PSNR / SSIM / MAE 最好；
   - LPIPS 明显更差，说明感知质量不稳定；
   - edge IoU 最低，说明更容易出现结构错位或幻觉纹理；
   - 适合作为数值误差 baseline，不建议直接作为视觉质量最优方案。

2. **flow**
   - PSNR / SSIM 优于 linear；
   - gap=2、gap=4 时 LPIPS 优于 learned_unet；
   - gap=8 时明显退化，说明大位移 / 遮挡下光流失败；
   - 适合小位移场景，工程上可作为纯 RGB 主 baseline。

3. **linear**
   - PSNR / SSIM 最差；
   - LPIPS 总体最好，因为输出更平滑、没有明显流场错位；
   - 画面更糊，动态细节差；
   - 适合极低算力兜底，不适合高质量插帧。

## 7. 伪影 / 裂隙 / 空洞判断

- **伪影**：
  - `learned_unet` 的 LPIPS 偏高，可能存在轻微幻觉纹理或结构不自然；
  - `flow` 在大间隔下容易产生 warp 边缘伪影。
- **裂隙**：
  - `flow` 在 gap=8 时 SSIM / LPIPS 均下降，说明遮挡区域可能有撕裂或错位；
  - `learned_unet` 的 edge IoU 更低，也提示结构断裂风险更高。
- **空洞**：
  - 三种方法都会继承输入帧中的黑色未覆盖区域；
  - 该场景实际 GT 本身存在约 50% 黑色背景，因此不能把 dark ratio 直接等价为空洞。
  - 真正判断空洞应比较 GT 与插帧的黑区边界是否一致。

## 8. 结论

1. **纯 RGB 插帧在 3DGS 环绕序列上可用，但质量有限。**
   - 小间隔（gap=2）效果较好；
   - 大间隔（gap=8）明显退化。
2. **数值最优不等于视觉最优。**
   - `learned_unet` PSNR / SSIM 最好；
   - `flow` 在感知指标上更均衡；
   - `linear` 最平滑但最糊。
3. **没有深度 / motion vector 时，大位移与遮挡是主要瓶颈。**
   - 纯 RGB 方法在 gap=8 时难以保持结构一致；
   - 伪影主要来自遮挡、边缘错位和 hallucination。
4. **如果要继续提升，建议引入 3DGS 自身的伪深度 / 伪 motion vector，或使用更强的通用 VFI 模型（RIFE / FILM / AMT）。**

## 9. 输出位置

- 渲染帧：
  ```text
  analysis_outputs/garden_orbit_interpolation/frames
  ```
- 插帧结果：
  ```text
  analysis_outputs/garden_orbit_interpolation/pure_rgb
  ```
- 指标：
  ```text
  analysis_outputs/garden_orbit_interpolation/pure_rgb/metrics.csv
  ```
- 视觉审计：
  ```text
  analysis_outputs/garden_orbit_interpolation/visual_audit
  ```
- 汇总对比图：
  ```text
  analysis_outputs/garden_orbit_interpolation/pure_rgb/summary_sheet.png
  ```

## 10. 说明

- 本实验未使用真实深度图或 motion vector。
- `learned_unet` 是在该 3DGS 场景上训练的局部模型，不代表通用视频插帧能力。
- 由于当前环境无法联网下载 RIFE / FILM / AMT 预训练权重，本报告只比较本地可复现的三种纯 RGB 方法。

## 11. 多模态评估说明

当前环境中没有可用的本地视觉-语言模型，`ollama` 仅安装 `qwen2.5` 文本模型，无法直接读取图像；`view_image` 工具也不支持当前模型。因此本报告的“视觉审计”使用：

- 图像误差热力图；
- 暗区比例；
- 边缘密度；
- 边缘 IoU；
- 拉普拉斯模糊度；
- LPIPS 感知指标；

作为替代的多模态辅助评估。若后续接入 GPT-4V / Qwen-VL / LLaVA，可直接把 `summary_sheet.png` 和三联图输入模型，补充人工式伪影描述。
