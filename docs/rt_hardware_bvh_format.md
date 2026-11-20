# 硬件光追 BLAS/BVH 包围盒现状调研（AABB vs OBB）

> 日期：2026-11-20  
> 目的：回答"当前硬件光追的 BLAS 用的是 AABB 还是 OBB"，为 3DGS 光追求交的收益主张提供对手基线。

---

## 1. 结论速览

**当前硬件 BLAS/BVH 普遍使用 AABB；只有 AMD RDNA 4（2025，RX 9000 / PS5 Pro）首次在硬件中引入 OBB 节点。没有任何厂商提供原生高斯/椭球求交单元。**

| 厂商/架构 | 包围盒 | 叶图元 | 关键硬件单元 |
|-----------|--------|--------|-------------|
| **NVIDIA** RTX（Ampere/Ada/Blackwell RT Core） | **AABB** | 三角形（+ 自定义图元：AABB/线性曲线/球） | RT Core（BVH 遍历 + ray-triangle + ray-box 硬件加速） |
| **Intel** Arc Xe-HPG / Xe2 | **AABB** | 三角形 | RTU（Ray Tracing Unit：traversal + AABB box + triangle） |
| **AMD** RDNA 2 / RDNA 3 | **AABB**（4 宽节点，FP16/FP32） | ≤2 三角形 | Ray Accelerator |
| **AMD RDNA 4**（2025） | **OBB**（节点带旋转矩阵）+ BVH8（8 宽） | ≤8 三角形 | 新一代 Ray Accelerator |

---

## 2. NVIDIA：AABB 路线（TLAS/BLAS + 三角形）

- **结构**：两级加速结构——TLAS（Top-Level，世界空间实例）→ BLAS（Bottom-Level，物体空间三角形）。BLAS 用 AABB（可自定义），TLAS 用 AABB（包围实例）。
- **RT Core 硬件加速的是**：AABB 求交（ray-box）＋ 层次 BVH 遍历（见 ASPLOS'24 论文——RT Core 的 AABB 求交与 BVH 遍历由专用硬件实现）。
- **AABB 死区问题的补救**（NVIDIA 专利，仍不用 OBB）：
  - **multi-box comlet**：一个图元拆分成多个 AABB 组合，减少贴合空隙；
  - **compressed comlet**：压缩存储；
  - **Transform Bounding Box Testing（TBT）**：在变换空间中做高精度盒测试。
- **含义**：NVIDIA 宁可"拆多盒"也不"旋转盒"，说明其对自有硬件 AABB 数据通路的坚持。

## 3. Intel：最传统的 AABB 路线

- **RTU（Ray Tracing Unit）** 三个固定功能块：ray traversal、ray-box（AABB）求交、ray-triangle 求交。
- **规格**：每条 RTU 2 条遍历流水线；12 ray-box/时钟，1 ray-triangle/时钟。
- **BVH 缓存**：专用缓存加速加速结构访问。
- **含义**：最直接的"AABB + 三角形"路线，无 OBB、无椭球。

## 4. AMD：唯一已落地 OBB 的厂商

### 4.1 RDNA 2 / 3（AABB 时代）
- 内部节点 AABB，4 宽；支持 FP16 / FP32 两种 AABB 节点格式。
- 指导原则（GPUOpen）：**在物体本地坐标系对齐三角形以收紧 BLAS**（AABB 对世界轴向敏感）。

### 4.2 RDNA 4（2025，OBB 时代）
- **内部节点改用 OBB**：每个 box 节点编码一个**唯一旋转矩阵**，射线进入该节点时被变换到 OBB 空间做求交。
- 目的是消除斜向几何（如 45° 脚手架杆）的 AABB 死区，显著减少假阳性求交。
- **实测收益约 ~10% 遍历加速**（随几何变化），论文示例场景 RE:3 消除遍历热点。
- 配套变化：**BVH8**（8 宽取代 4 宽）、每叶 ≤8 三角形（原 ≤2）、64B 高精度盒节点、双求交引擎。
- RRA v1.8 能可视化每节点的 OBB 旋转矩阵（单位阵 = 普通 AABB）。
- **注意**：RDNA 4 的 OBB 仍然只是**内部节点**的包围盒，**叶图元仍是三角形**，没有原生椭球/高斯求交。

---

## 5. 对本项目（3DGS 光追收益主张）的意义

| 对手基线 | 我方收益主张 | 依据 |
|---------|-------------|------|
| **NVIDIA RT Core（AABB + 三角形）** | **4.34×（叶节点 14.4×）** 成立 | exp2 |
| **AMD RDNA 4（OBB 节点）** | **~1.06×，基本归零** | exp3 |
| 任一路线 vs 解析椭球 | **精确性优势（0 FP、精确 t）**始终成立，但非性能论点 | exp3 质量指标 |

**两条关键洞察：**

1. **"OBB 已进入主流硬件"意味着 AABB 这个前提正在消失**。若论文对手是 RDNA 4 一类硬件，专用高斯求交单元的指令收益主张不成立（1.06×）。
2. **包围盒形状改进有天花板**：RDNA4 厂商实测 OBB 只带来 ~10% 遍历加速，与本项目 exp3 的"OBB 替换 AABB 后整机收益仅个位数百分比"一致——真正的增益在**叶图元本身**（三角形化 vs 解析求交），不在包围盒。

---

## 6. 参考来源

- [NVIDIA RTX 最佳实践（AABB/BLAS/TLAS 定义，multi-box comlet）](https://developer.nvidia.cn/blog/best-practices-using-nvidia-rtx-ray-tracing/)
- [NVIDIA 专利 US20240095993A1（AABB + TBT + 多盒 comlet）](https://patentimages.storage.googleapis.com/0d/f2/9c/2bc5bb638219fe/US20240095993A1.pdf)
- [ASPLOS'24 "Selective L2-LUT on RT Core"（RT Core：AABB 求交 + BVH 遍历由硬件实现）](https://horizon-lab.org/pubs/asplos24-juno.pdf)
- [Oregon State 讲义（BLAS = model-space AABB，TLAS = world-space AABB）](https://web.engr.oregonstate.edu/~mjb/vulkan/Handouts/AccelerationStructures.1pp.pdf)
- [AMD RRA v1.8（RDNA4 引入 OBB + BVH8 + 每叶 8 三角形）](https://gpuopen.com/learn/radeon_raytracing_analyzer_v1-8_support_for_rx9000_series_gpus_and_more/)
- [AMD RDNA4 ISA PDF（OBB 节点 / box_sorting_heuristic / box_node_64B 描述符字段）](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna4-instruction-set-architecture.pdf)
- [AMD 专利 "Testing Ray for Intersection with Oriented Bounding Boxes"](https://www.freepatentsonline.com/y2024/0221284.html)
- [Intel Arc RT 开发者指南（RTU = AABB box + triangle + traversal 硬件）](https://www.intel.com/content/www/us/en/developer/articles/guide/real-time-ray-tracing-in-games.html)
- [Intel GameDev 2023 架构 PDF（12 box/clock, 1 tri/clock）](https://game.intel.com/wp-content/uploads/2024/02/GameDev2023_Scalable_Ray_Tracing_v2.pdf)
