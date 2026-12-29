# DexMani Real

DexMani Real 用于 xArm7 机械臂与 XHand 灵巧右手的真机操作实验。VR 示教时，机械臂跟随手腕的相对运动，灵巧手跟随手形。策略部署后，操作者可以通过 DAgger 接管机器人，录制纠正动作。

[真机实验指南](scripts/README.md) · [物体跟踪与点云](third_party/cordvip_geometry/README.md) · [实验配置](dexmani_real/configs/presets/) · [代码规范](code_style.md)

## 从示教到部署

```mermaid
flowchart LR
    Demo[VR 示教] --> Raw[Raw 单轮录制]
    Raw -->|验收与对齐| Data[Zarr 训练集]
    Data -->|dexmani_policy 训练| Model[策略模型]
    Model --> Run[真机部署]
    Run -->|DAgger 接管与录制| Raw
    Raw --> Replay[轨迹回放]
```

**Raw** 保存每轮实验的传感器数据和控制记录。可以直接查看录制，或选取连续片段回放臂手目标，无需加载策略模型。

**Zarr** 按整轮验收，每轮最多导出一个连续训练段，将动作前可见的观测与通过回执检查的控制目标配对。动作标签表示已提交的目标，实际姿态以关节反馈为准。

训练和部署共用观测处理方法，可按任务选用关节状态、触觉、图像或点云。
