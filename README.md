# DexMani Real

DexMani Real 用于在 xArm7 机械臂与 XHand 灵巧右手上开展真机实验，支持 VR 示教、训练数据构建、策略部署和轨迹回放。

## 实验流程

```mermaid
flowchart LR
    Demo[VR 示教] --> Raw[Raw 单轮录制]
    Raw -->|验收与对齐| Data[Zarr 训练集]
    Data -->|dexmani_policy 训练| Model[策略模型]
    Model --> Run[真机部署]
    Run -->|DAgger 人工接管与录制| Raw
    Raw --> Replay[轨迹回放]
```

独立项目 `dexmani_policy` 使用 Zarr 数据集训练策略。部署后，操作者可以通过 DAgger 接管机器人，录下纠正动作供下一轮训练。轨迹回放直接使用 Raw 中的臂手目标，无需训练模型。

## 核心模块

示教、策略部署和回放的区别在于动作来源。三者共用臂手控制接口，由设备层统一检查运动约束、提交目标并处理反馈。

| 职责 | 模块 | 作用 |
| --- | --- | --- |
| 实验编排 | [experiments](dexmani_real/experiments/) | 管理会话和单轮实验，协调观测、控制权切换、录制与停止。 |
| 人工示教 | [teleoperators](dexmani_real/teleoperators/) · [retargeting](dexmani_real/retargeting/) | 将腕部相对运动映射为机械臂末端目标，将手部关键点映射为灵巧手关节目标。 |
| 策略执行 | [policies](dexmani_real/policies/) | 根据观测历史预测一段动作，按控制周期逐步执行。 |
| 运动控制 | [kinematics](dexmani_real/kinematics/) · [robots](dexmani_real/robots/) | 通过微分逆运动学将末端目标转换为关节目标，在关节限位、速度和工作空间约束下控制臂手。 |
| 观测构建 | [observations](dexmani_real/observations/) · [object_tracking](dexmani_real/object_tracking/) | 对齐关节、触觉和相机数据，按策略需要生成图像、场景点云或手部与物体点云。 |
| 数据构建 | [datasets](dexmani_real/datasets/) | 保存原始数据流和控制记录，按整轮验收，再按连续片段组织训练样本。 |

## 控制与数据如何对应

**观测以动作前可见的数据为准。** 各设备独立采样。每个控制周期记录当时可用的样本范围，在线推理与离线导出在这个范围内按采样时间对齐观测，并用同一套方法计算特征。

**动作标签来自已提交的目标。** 操作者或策略提出的动作经过运动学求解或限速后，可能与最终目标不同。Raw 分别记录动作请求、提交目标、设备回执和关节实测值。训练使用通过回执检查的目标，机器人是否到位由实测反馈判断。

[实验流程与脚本入口](scripts/README.md) · [物体位姿跟踪与点云](third_party/cordvip_geometry/README.md)
