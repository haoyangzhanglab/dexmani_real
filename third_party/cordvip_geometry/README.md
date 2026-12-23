# cordvip_geometry

`cordvip_geometry` 根据米制物体网格和 RGB-D 序列，逐帧估计场景中每个刚体的六自由度位姿。它输出物体系到彩色相机系的变换 `T_color_from_object`，由 [DexMani Real](../../docs/object_reconstruction.md) 结合相机外参和固定模板生成机器人基座系下的点云。

## 输入与输出

| 数据 | 含义 |
| --- | --- |
| 物体模型 | 每个物体对应一个米制三角网格和一段用于视觉定位的文本描述 |
| [RGBDFrame](src/cordvip_geometry/camera.py) | 同一彩色相机像素网格上的 RGB 与米制深度，以及内参、畸变参数、来源帧号和时间戳 |
| [SceneResult](src/cordvip_geometry/tracking.py) | 当前帧接受的物体位姿、质量指标和其余物体的失败原因。每个位姿为 4 × 4 齐次变换，平移单位为米 |

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护跟踪状态。一个物体暂时不可见时，其他物体仍可继续更新。

1. **准备几何模型**　[网格模块](src/cordvip_geometry/mesh.py)读取 CAD，或用 [Hunyuan3D](src/cordvip_geometry/reconstruction.py) 从单张参考图重建形状。按已知单位或实测尺寸确定尺度，保留网格原点与朝向。
2. **首次定位**　[Grounding DINO 与 SAM2](src/cordvip_geometry/segmentation.py)根据文本找到目标并提取掩码。[FoundationPose++](src/cordvip_geometry/foundationpose.py)将网格与掩码内的 RGB-D 观测配准，按评分顺序验证候选位姿。
3. **连续跟踪**　[Cutie](src/cordvip_geometry/cutie.py) 将掩码传播到新帧。[卡尔曼滤波器](src/cordvip_geometry/kalman.py)根据时间间隔预测物体运动，结合当前掩码位置给出位姿初值。FoundationPose++ 用当前帧细化候选。
4. **几何验证**　将候选位姿下的网格投影回相机，比较渲染深度、实测深度和前景轮廓。连续跟踪与重新配准还会检查网格中心是否与掩码内的深度一致。

## 遮挡与恢复

初次配准和失效后的重新配准都要求几何验证通过。连续跟踪还要区分观测不足与观测冲突。

| 验证结果 | 连续跟踪如何处理 |
| --- | --- |
| `VALID` | 接受位姿，更新运动状态 |
| `OCCLUDED` | 可见证据不足，保留已有状态，本帧不输出该物体的位姿 |
| `LOST` | 深度或轮廓不一致。默认仍可接受通过刚体几何和中心检查的候选。严格模式下拒绝该候选 |

尚未定位的物体会继续尝试检测与配准。已跟踪物体的中心检查失败，或严格模式下出现 `LOST` 时，默认从后续帧尝试恢复。恢复期间继续传播掩码，前景与深度证据充足后重新搜索旋转候选。
