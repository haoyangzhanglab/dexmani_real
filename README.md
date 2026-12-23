# DexMani Real

DexMani Real 用 xArm7、XHand 右手和 RealSense 完成灵巧操作实验。操作者通过 VR 采集示教，策略从示教中学习，再回到同一套设备上执行。策略运行中，操作者可以接管并补充纠正数据。

## 整体架构

```mermaid
flowchart TD
    VR["VR 腕姿与手形"] --> Teleop["遥操作重定向"]
    State["臂手反馈"] -->|实测关节角| Teleop
    State --> Features["观测对齐与特征构建"]
    Camera["RGB-D 相机"] --> Features
    Features --> Policy["策略推理与动作调度"]
    Teleop --> Control["臂手目标校验与提交"]
    Policy --> Control
    Replay["已审核的回放轨迹"] --> Control
    Control --> Robot["xArm7 与 XHand"]
    Robot --> State
```

[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责模型训练与推理。Real 负责真机侧的数据和控制。

- **离线学习**　Real 将传感器数据、动作目标和设备回执保存在原始录制（Raw）中，审核并分段后导出 Zarr 训练集，供 Policy 训练。
- **在线执行**　Real 将传感器数据转换为模型观测，调用 Policy 预测动作序列，再逐拍转换为设备目标。在线和离线共用观测对齐与特征计算。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| [experiments](dexmani_real/experiments/) · [runtime](dexmani_real/runtime/) | 组织示教、评估与回放，管理每轮实验的控制时钟、观测快照和控制权切换 |
| [calibration](dexmani_real/calibration/) · [geometry](dexmani_real/geometry/) | 标定 VR 朝向、相机外参和桌面，提供坐标变换、正向运动学和几何采样 |
| [teleop](dexmani_real/teleop/) · [control](dexmani_real/control/) | 将腕姿和手形映射到机器人，求解受约束的机械臂逆运动学 |
| [perception](dexmani_real/perception/) · [deploy](dexmani_real/deploy/) | 对齐多路观测，计算策略特征，调度预测窗口并解码动作 |
| [devices](dexmani_real/devices/) | 采集原生反馈，检查目标和时效，执行机械臂轨迹与手部指令，记录设备回执 |
| [data](dexmani_real/data/) | 保存原始录制，审核动作，按连续片段构建训练集和开环评估窗口 |

## 算法流程

- **示教与学习**　[腕姿映射与手部重定向](docs/hand_retargeting.md)生成臂手目标。[观测对齐与动作监督](docs/data.md)将原始反馈、目标和回执整理为训练样本。
- **视觉表征**　[场景与手物点云](docs/object_reconstruction.md)说明如何从 RGB-D、机器人模型和[物体位姿跟踪](third_party/cordvip_geometry/README.md)构建基座系点云。
- **闭环评估**　[策略部署](docs/policy_deployment.md)将预测序列逐拍转换为控制目标。[DAgger 人工纠正](docs/dagger.md)把策略访问到的困难状态与人工动作配对，补充下一轮训练数据。

## 控制边界

遥操作、策略执行和回放共用[臂手提交入口](dexmani_real/devices/robot.py)。机械臂通过 [Ruckig 轨迹生成器](dexmani_real/devices/arm/trajectory.py)限制速度、加速度及加速度变化率，XHand 接收各手指的关节目标。系统区分请求、实际提交的目标、设备回执和实测状态。判断是否到位需要查看后续反馈。

**系统未实现碰撞检测。** 关节限位和末端工作空间约束无法排除自碰或环境碰撞。示教、策略执行和人工接管中，XHand 单独报告过流时臂手仍可能运动。真机实验需要独立的硬件安全保护。
