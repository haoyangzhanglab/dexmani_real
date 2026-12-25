# DexMani Real

## 项目定位

DexMani Real 用于真机灵巧操作研究。项目以 xArm7 机械臂和 XHand 灵巧手（右手）为实验平台，支持 VR 遥操作示教、训练集构建、策略部署和轨迹回放。

模型训练由独立项目 `dexmani_policy` 完成。在 [DAgger 模式](dexmani_real/experiments/rollout/dagger.py)下，操作者可以通过 VR 接管机器人，纠正动作后再将控制权交还策略。接管期间的有效示教可用于下一轮训练。

## 整体架构

[实验模块](dexmani_real/experiments/)决定每个控制周期的动作来源。三种实验方式共用[臂手控制接口](dexmani_real/robots/)，统一检查运动约束、下发关节目标并读取设备反馈。

| 实验方式 | 动作来源 |
| --- | --- |
| [VR 遥操作](dexmani_real/teleoperators/vr/) | 将操作者的手腕位姿和手部关键点映射为机械臂与灵巧手的关节目标。 |
| [策略部署](dexmani_real/policies/) | 模型根据观测历史预测动作序列，策略模块按控制周期选取动作。 |
| [轨迹回放](dexmani_real/experiments/replay.py) | 从原始录制中选取通过预检的连续片段，按录制时的控制频率重放关节目标。 |

在线推理与离线导出共用[观测模块](dexmani_real/observations/)，按采样时间对齐关节、触觉和视觉数据，并用相同的方法计算特征。

[录制模块](dexmani_real/datasets/raw/)保存传感器数据、原始时间戳、控制命令和设备回执。[导出模块](dexmani_real/datasets/training/)将动作前的观测与通过回执检查的目标配对，写入 Zarr 训练集。

标定、采集、导出和部署命令见[实验脚本速查](scripts/README.md)。

## 代码风格

- 用函数和 NumPy 数组直接表达算法，用类管理跨控制周期的状态和设备资源。
- 在变量名和接口中标明坐标系、单位与时间来源，区分动作请求、已提交目标、设备回执和实测状态。
- 在读取外部数据、接收设备反馈和下发运动指令时校验，避免在算法内部重复检查。
