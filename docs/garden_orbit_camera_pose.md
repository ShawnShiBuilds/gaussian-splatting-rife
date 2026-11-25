# garden 3DGS 渲染图像准确位姿输出

## 1. 输出文件

`render_orbit_sequence.py` 现在会在渲染 3DGS 环绕序列时，额外导出每张图像的准确相机位姿：

- `manifest.json`
- `camera_poses.json`
- `camera_poses.csv`

这些文件与渲染图像一一对应，路径为：

```text
analysis_outputs/garden_orbit_interpolation/frames
```

## 2. 每帧位姿字段

每张图像包含：

- `index`
- `image_path`
- `yaw_deg`
- `camera_to_world`
- `world_to_camera`
- `position`
- `rotation_matrix`
- `quaternion_xyzw`
- `forward`
- `right`
- `up`
- `fx`
- `fy`
- `cx`
- `cy`
- `fovx`
- `fovy`
- `znear`
- `zfar`

其中：

- `camera_to_world` / `world_to_camera` 是 4×4 齐次矩阵，按行优先展开成 16 个数字。
- `position` 是相机在世界坐标下的位置。
- `rotation_matrix` 是 3×3 旋转矩阵。
- `quaternion_xyzw` 是四元数。
- `fx`, `fy`, `cx`, `cy` 是针孔相机内参。
- `forward`, `right`, `up` 是相机坐标系朝向。

## 3. Practical-RIFE 与相机位姿结合方式

Practical-RIFE A6I 本身只接受两帧 RGB 和 `timestep`，不直接接受相机位姿。若要利用位姿，可以考虑：

1. **直接插值相机位姿并重新渲染**
   - 用 `camera_to_world` 插值中间位姿；
   - 直接渲染 3DGS 得到中间视角；
   - 这是质量上限，也是最稳定方案。

2. **几何 warp 后再送入 RIFE**
   - 先用相机位姿和深度把两帧图像 warp 到中间视角；
   - 再用 RIFE 做 refinement；
   - 适合只保留两帧 RGB 输入、但允许额外几何信息的场景。

3. **把位姿作为额外条件输入改造 RIFE**
   - 把相对位姿、光流先验或几何 warp 结果作为额外通道；
   - 需要微调或重新训练 RIFE；
   - 适合需要端到端学习位姿感知插帧的情况。

## 4. 当前已导出的位姿文件

```text
analysis_outputs/garden_orbit_interpolation/frames/camera_poses.json
analysis_outputs/garden_orbit_interpolation/frames/camera_poses.csv
analysis_outputs/garden_orbit_interpolation/frames/manifest.json
```
