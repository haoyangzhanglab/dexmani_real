# 场景点云与手物点云

场景点云保留相机当前看到的表面。手物点云把固定的手部和物体模型放到当前姿态，即使手指挡住了物体的一部分，策略仍能获得这部分表面的估计位置。三类点云都在 xArm7 基座系下表示，坐标单位为米。

| 表征 | 几何来源 | 每帧如何更新 |
| --- | --- | --- |
| `point_cloud` | 相机实测的可见表面 | 从 RGB-D 重新生成带颜色的 XYZ 点 |
| `hand_pointcloud` | XHand 各连杆的表面模板 | 用实测关节角计算连杆位姿，逐段变换模板点 |
| `object_pointcloud` | 任务中各刚体的表面模板 | 用跟踪位姿变换各物体的点，按固定顺序拼接 |

## 场景点云

[相机几何模块](../dexmani_real/geometry/camera.py)将原生深度反投影为三维点，再投影到彩色图像上获取颜色。深度和彩色传感器视角有差异，取色时还要判断该点在彩色图像中是否可见。

[场景点云处理器](../dexmani_real/perception/pointcloud.py)过滤深度噪声，按标定桌面和工作区域裁剪，再做体素降采样与邻域离群点过滤。点数过多时用最远点采样覆盖表面，点数不足时重复有效点。空场景视为观测缺失。

## 固定模板与位姿变换

CordViP 使用手部和物体两组点云。[模板生成模块](../dexmani_real/data/hoi/templates.py)按网格表面积采样候选点，再用[最远点采样](../dexmani_real/geometry/sampling.py)确定点序。模板只采样一次，因此同一索引在不同帧中对应同一处模型表面。

- **手部**　[正向运动学](../dexmani_real/geometry/kinematics.py)根据对齐后的臂手关节角计算每个连杆在基座系下的位姿。[特征模块](../dexmani_real/perception/features.py)将各段局部模板点变换到基座系。
- **物体**　[任务网格](../dexmani_real/data/hoi/reconstruction.py)来自米制 CAD 或按实测尺寸缩放的单图重建结果。[几何跟踪器](../third_party/cordvip_geometry/README.md)估计各物体在彩色相机系下的位姿。所有任务物体共用 1024 个模板点。

以物体上的一个齐次坐标点为例，[物体点云模块](../dexmani_real/perception/hoi.py)先应用跟踪位姿，再应用[手眼标定](../dexmani_real/calibration/camera/hand_eye.py)得到的相机外参。

$$
p_{\mathrm{base}} =
T_{\mathrm{base} \leftarrow \mathrm{color}}\,
T_{\mathrm{color} \leftarrow \mathrm{object}}\,
p_{\mathrm{object}}
$$

网格尺度影响物体大小，跟踪误差影响单个物体的姿态，相机外参误差会使整组物体相对机械手偏移。

## 在线跟踪与离线标注

[在线跟踪](../dexmani_real/deploy/hoi_worker.py)与[离线标注](../dexmani_real/data/hoi/annotation.py)共用相机投影、任务模板和跟踪算法。只有同一帧中所有任务物体的位姿都可用，才能形成完整场景。

短暂缺失时可以沿用同一连续段内最近的完整场景，保留其原始时间和配图。超过时效后，在线控制等待新观测，离线导出默认剔除该行并分段。离线回补可利用未来帧恢复缺口，这类数据需单独分析，依赖它训练的检查点无法用于在线部署。
