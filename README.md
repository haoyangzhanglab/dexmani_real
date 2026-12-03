# DexMani Real

DexMani Real 面向 xArm7 与 XHand 的真机灵巧操作研究，负责 VR 遥操作、示教采集、训练数据导出、策略部署和轨迹回放。配套项目负责策略训练并提供模型推理接口。[dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)

## 整体架构

```mermaid
flowchart TD
    vr["VR 腕部与手部输入"] --> teleop["遥操作"]
    camera["相机 RGB-D"] --> obs["观测采集"]
    robot["xArm7 与 XHand"] -->|实测反馈| obs
    obs --> teleop
    obs --> deploy["策略部署"]
    teleop --> control["运动约束与设备提交"]
    deploy --> control
    control --> robot
    obs --> raw["Raw 实验记录"]
    control -->|已提交目标| raw
    raw --> zarr["Zarr 训练数据"]
    zarr --> train["dexmani_policy 训练"]
    train -->|Checkpoint| deploy
    raw --> replay["轨迹回放"]
    replay --> control
```

## 实验流程

1. **标定与示教。** 标定相机与 VR，采集遥操作示教并保存为 Raw。VR 接收与朝向标定依赖配套的 [Hand Tracking Streamer Python SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
2. **构建训练数据。** 按策略需要补充手物交互（HOI）标注，从 Raw 导出所需的 Zarr 数据。
3. **训练与部署。** 用 Zarr 训练策略，加载训练所得 Checkpoint，根据真机反馈闭环执行。可通过独立 DAgger 入口在同轮中接管并采集人工纠正。[部署与人工干预](docs/policy_deployment.md)
4. **检查与回放。** 可视化检查录制，或选择关节目标完整的连续段进行真机回放。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| [采集](dexmani_real/sensor/)与[感知](dexmani_real/perception/) | 采集相机和 VR 数据，根据实验需求构建几何与点云特征。 |
| [控制](dexmani_real/control/)与[设备](dexmani_real/robot/) | 将动作转换为受约束的关节目标，管理设备提交、实测反馈和停止。 |
| [遥操作](dexmani_real/teleop/) | 将操作者的腕部与手部运动映射为机械臂和灵巧手目标。 |
| [数据](dexmani_real/data/) | 记录实验观测和已提交目标，关联离线标注并导出训练数据。 |
| [部署](dexmani_real/deployment/)与[回放](dexmani_real/replay/) | 分别执行策略预测的动作和录制中的关节目标，共用设备控制。 |

## 专题文档

- [实验数据](docs/data.md)
- [手部重定向](docs/hand_retargeting.md)
- [物体重建与 HOI](docs/object_reconstruction.md)
- [策略部署](docs/policy_deployment.md)
