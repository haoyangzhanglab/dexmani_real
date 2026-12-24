# 一次控制拍的生命周期

假设第 40 拍模型要求合拢手指，第 41 拍相机里方块仍在桌上。要区分“模型没看到接触”“命令没有及时提交”和“目标已发出但手指尚未到位”，得把观测、命令和反馈放在同一条时间线上。

## 1. 先确定这一拍能看到什么

[会话](../dexmani_real/experiments/session.py)负责连接设备和启动采集进程。[单轮实验](../dexmani_real/experiments/episode.py)持有控制时钟、当前控制方和本轮录制器。设备通过[共享环形缓冲区](../dexmani_real/utils/shared_memory.py)发布样本，各自独立计数。

| 来源 | 默认频率 | 对一次决策的意义 |
| --- | --- | --- |
| xArm7 | 100 Hz 伺服，25 Hz 反馈 | 一个控制周期内会有多次伺服，反馈另行采样 |
| XHand | 30 Hz 反馈 | 关节、每指触觉时间和写入确认分别记录 |
| RealSense | 30 FPS | 彩色和深度可能复用不同的通道帧 |
| VR | 由追踪事件驱动 | 手腕和关键点分别携带时间与身份 |
| 控制循环 | 示教 16 Hz，点动 30 Hz | 策略使用训练周期，DAgger 接管沿用该周期，回放使用 Raw 的周期 |

[冻结快照](../dexmani_real/observations/snapshot.py)时，`slot` 标识计划时隙，`planned_ns` 是计划时刻。`control_ns` 记录开始读序号的时刻，随后依次读取各流最新序号，最后写入 `cutoff_ns`。即使两次读取间传感器发布了新样本，该拍也只引用已冻结的序号。

设备样本区分 `timestamp_ns` 和 `available_ns`。前者是来源时刻，后者是数据发布可用的时刻，使用主机单调时钟，不能直接当作 UTC。以[相机](../dexmani_real/cameras/realsense.py)为例，通道时钟记录主机首次收到该帧的时间，重复帧沿用原值，帧组取两路较早值。它不能给出精确的硬件曝光时刻。

## 2. 为什么加一张图会改变关节输入

[在线策略](../dexmani_real/policies/inputs.py)和[离线导出](../dexmani_real/datasets/training/samples.py)调用相同的[观测对齐函数](../dexmani_real/observations/alignment.py)。假设本拍截止于 1010 ms，流中只有下列样本可见，其他有效期检查均通过。

| 数据流 | 可见时间（ms） | 只用关节 | 加入 RGB |
| --- | --- | --- | --- |
| 臂 | 960、1000 | 取 1000 | 插值到 990 |
| 手 | 975、1008 | 插值到 1000 | 插值到 990 |
| 彩色帧 | 990 | 不使用 | 取 990 |

只用关节时，两路最新时间中较早的是 1000 ms。加入 RGB 后，最后可用的彩色帧把共同参考时刻拉到 990 ms。手部 1008 ms 的样本可作插值右端，因为它在本拍冻结前已经可用。

- 每路只查冻结序号及其之前最多 16 个样本。末个样本必须已在截止时间前或当时发布。关节线性插值要求左右端包围参考时刻，间隔最多为该路两个反馈周期。有效期从左端或精确命中时刻计算。
- RGB 或深度按各自时钟选最近帧，等距取较新帧。场景点云要求两路同步，配图与参考时刻间距不超过一个相机周期。物体跟踪固定引用来源帧，且不能早于本段 `camera_floor`。
- 触觉取参考时刻及之前最后一个手部样本，逐指检查时间，最旧一指决定该通道的有效期。任一必需输入过期都会影响整组观测。
- `reference_ns` 表示共同参考时刻，`source_ns` 取本次对齐所依赖的最早来源时刻。提交前可以另读更新的臂手状态用于求解与复核，记在 `control_arm_sequence` 和 `control_hand_sequence`，原始观测序号保持不变。

## 3. 从请求到关节目标

VR 入口将手腕变化映射到末端，用[手部重定向](../dexmani_real/retargeting/xhand.py)生成手指目标。末端控制经过 [Pink 差分 IK](../dexmani_real/kinematics/differential_ik.py)。关节策略和回放直接提供关节目标。机械臂伺服侧用 [Ruckig](../dexmani_real/robots/xarm7/trajectory.py)生成受运动约束的轨迹。

[臂手提交](../dexmani_real/robots/xarm7_xhand.py)先检查反馈、关节目标、步长和剩余预算，再发布臂命令并发起手部写入。两台设备可能出现部分提交，不能把其中一侧成功推断为另一侧也成功。

| 证据 | 能确认的事实 |
| --- | --- |
| `request[:request_size]` | 控制方提出的原始请求，含义取决于控制方和动作空间 |
| `arm_target`、`hand_target` | 此次提交尝试使用的关节目标 |
| `arm_published_ns`、`arm_taken_ns` | 臂目标何时发布，控制进程何时取走 |
| `servo_ok`、`servo_returned_ns` | 臂侧首次伺服调用是否成功及其返回时刻 |
| `sdk_codes`、`hand_confirmed_ns` | 手部 SDK 返回码和写入确认时刻 |
| 后续 `streams/arm`、`streams/hand` | 实际关节运动。是否抓住物体还要结合触觉、图像或任务判据 |

`stage=complete` 表示联合提交流程已完成。首次伺服回执单独补齐。读取器还会检查命令顺序、期限、过流和手部确认，手部确认必须严格早于 `submit_by_ns`。可直接查看[逐拍判定](../dexmani_real/datasets/raw/actions.py)及[反查示例](data/trace.md)。

## 4. 控制被打断时

离合或控制权切换会进入保持，清空原预测上下文。尚未完成的旧推理可以结束，其结果不能接入新窗口。控制恢复需要新的有效观测和停稳检查。取消、设备故障或提交失败可能结束本轮，现场先确认设备状态，再检查 `episode.json`、命令的 `stage` 与失败报告。

[录制器](../dexmani_real/datasets/raw/recorder.py)按流保存原生样本，收尾时固定本轮边界，完成写入后发布目录。[训练导出](../dexmani_real/datasets/training/export.py)在此基础上再筛控制方、新目标与观测质量。排查缺行时依次检查段边界、设备回执、监督来源、观测时间与特征转换。

## 机制来源与署名

| 上游实现 | 本项目相关部分 |
| --- | --- |
| [LeRobot ActionQueue](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/policies/rtc/action_queue.py) · Apache-2.0 | [动作块与 RTC 前缀](../dexmani_real/policies/action_chunking.py) |
| [EgoSteer robot-stack](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py) · Apache-2.0 | [人工接管与交还](../dexmani_real/experiments/rollout/dagger.py) |
| [DexRoam EpisodeCaptureManager](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/storage/episode_manager.py) · MIT | [录制生命周期](../dexmani_real/datasets/raw/recorder.py) |
| [ManiUniCon ReplayBuffer](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/replay_buffer.py) · MIT，源自 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/common/replay_buffer.py) | [Zarr 追加与分段](../dexmani_real/datasets/training/export.py) |

- LeRobot · Copyright 2025 The HuggingFace Inc. team. All rights reserved.
- DexRoam · Copyright (c) 2026 Rui Zhou
- ManiUniCon · Copyright (c) 2025 Zhengbang Zhu, Minghuan Liu

[实验手册](README.md) · [脚本索引](../scripts/readme.md)
