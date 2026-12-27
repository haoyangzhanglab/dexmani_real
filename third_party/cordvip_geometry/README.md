# cordvip_geometry

`cordvip_geometry` 根据物体网格和 RGB-D 序列，逐帧估计多个刚体相对于彩色相机的位置和朝向。DexMani Real 将这些位姿与固定的表面点模板结合，生成机器人基座坐标系下的物体点云。

## 从物体模型到位姿

**准备网格。** 跟踪可以直接使用已有的米制网格。缺少网格时，先从参考图中分割出物体，再用 [Hunyuan3D](src/cordvip_geometry/reconstruction.py) 重建形状，按实测尺寸[缩放网格](src/cordvip_geometry/mesh.py)。网格确定物体的形状和尺度，后续每帧只需估计它的刚体运动。

**逐帧跟踪。** [SceneTracker](src/cordvip_geometry/tracking.py) 接收对齐到同一像素网格的彩色图像与深度图，为每个物体独立维护跟踪状态。

| 阶段 | 核心机制 |
| --- | --- |
| 首次定位 | [Grounding DINO 与 SAM 2](src/cordvip_geometry/segmentation.py) 根据文字提示检测并分割物体。[FoundationPose++](src/cordvip_geometry/foundationpose.py) 将网格与 RGB-D 观测配准，估计初始位姿。 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 将掩码传播到后续帧。[卡尔曼滤波器](src/cordvip_geometry/kalman.py) 结合历史运动和当前掩码位置预测初值，FoundationPose++ 再细化位姿。 |
| 遮挡与恢复 | 跟踪器对照网格渲染结果、实测深度和前景轮廓。可见证据不足时保留历史状态，跳过该物体本帧的输出。位姿或中心检查失败后，默认从后续帧尝试重新配准。 |

首次定位和恢复都要求深度与轮廓支持候选位姿。连续跟踪的默认条件较宽松，候选通过刚体和中心检查后，即使深度或轮廓出现冲突，仍可能被接受。一个物体暂时丢失时，其余物体可以继续更新。

## 从位姿到物体点云

DexMani Real 为每个物体采样一次表面点，保存在物体局部坐标系中。每帧先用跟踪位姿把模板点变换到彩色相机坐标系，再用相机外参变换到机器人基座坐标系。这样，同一个点在不同帧始终对应网格上的同一位置。

[在线部署](../../dexmani_real/object_tracking/online.py)与[离线标注](../../scripts/hoi/annotate_episodes.py)共用[帧转换和跟踪逻辑](../../dexmani_real/object_tracking/task.py)。跟踪器可以只返回部分物体的位姿，策略输入则需要同一帧中所有任务物体的位姿。

- **在线部署**处理最新的同步 RGB-D 帧。位姿齐全时才发布新的物体点云，点云沿用原始相机帧的采样时间。
- **离线标注**按录制顺序处理同步帧，逐物体保存位姿和有效标记。[导出训练集](../../dexmani_real/datasets/training/samples.py)时，从该控制周期可见的相机帧中选取最近的完整标注，按原始帧时间检查时效，再生成点云。
