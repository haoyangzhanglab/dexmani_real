# DexMani Real

DexMani Real 面向 xArm7 与 XHand 的真机灵巧操作研究，负责 VR 遥操作、示教采集、训练数据导出、策略部署和轨迹回放。配套项目负责策略训练并提供模型推理接口。[dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)

## 安装与离线检查

在 Linux、Python 3.10 或以上版本的环境中，从仓库根目录安装。机器人模型和标定文件按源码目录定位，建议使用可编辑安装。

```bash
python -m pip install -e '.[control,geometry,interactive,visualization]'
python -m pip install pytest -e 'third_party/cordvip_geometry[mesh]'
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

真机实验环境还需安装 xArm Python SDK、厂商的 `xhand_controller`、`pyrealsense2` 和 VR 的 Python SDK。策略部署需要在同一环境安装配套的 `dexmani_policy`，相邻检出时可运行 `python -m pip install -e ../dexmani_policy`。环境配齐后用 `pytest -q` 运行离线回归测试。[VR SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)

## 整体架构

传感器进程发布 RGB-D 和 VR 帧，设备进程发布实测关节与触觉反馈。控制进程按当前任务读取观测，保留各来源的主机单调时间。VR 遥操作和末端策略通过 IK 生成关节目标，关节策略直接映射到关节目标。键盘 Jog 用按键增量和实测臂姿点动，Replay 从 Raw 读取绝对关节目标。各入口共用设备层的命令校验、反馈时效和停止机制。

```mermaid
flowchart TD
    sensors["RGB-D 相机 / VR"] --> obs["按需读取观测"]
    robot["Robot 提交目标 · xArm7 / XHand 设备进程"] -->|实测反馈| obs
    obs --> vr["VR 示教 / DAgger 人工接管"]
    obs --> policy["策略部署 / DAgger 策略控制"]
    robot -->|实测反馈| jog["键盘 Jog"]
    vr --> map["动作映射 · 末端 IK / 关节约束"]
    jog --> map
    policy --> map
    map --> robot
    robot --> receipts["臂目标邮箱发布时间 / 手部 SDK 写入回执"]
    obs --> raw["启用录制时写 Raw"]
    receipts --> raw
    raw --> replay["Replay 选段并校验关节目标与起点"]
    replay --> robot
    raw --> hoi["离线 HOI 标注"]
    raw --> export["Zarr 导出"]
    hoi -->|选用物体点云时| export
    export --> train["dexmani_policy 训练"]
    train -->|检查点| policy
```

Raw 将观测与本拍的提交回执对齐。臂目标发布后可能被下一目标覆盖，手部 SDK 回执确认写入返回，实际到达的位置由关节反馈记录。训练样本按 Raw 连续段导出，DAgger 只录制人工纠正段。[实验数据](docs/data.md)

### 核心模块

| 模块 | 职责 |
| --- | --- |
| [config](dexmani_real/config/) | 组合实验配置、设备参数、运行预算和输入校验。 |
| [calibration](dexmani_real/calibration/) | 相机外参、桌面平面和 VR 朝向标定。 |
| [sensor](dexmani_real/sensor/) | 采集 RealSense 与 VR 数据，记录帧身份及接收时间。 |
| [ipc](dexmani_real/ipc/) | 共享内存环和传感通道，支持跨进程发布和读取快照。 |
| [runtime](dexmani_real/runtime/) | 组装与检查观测，管理键盘、操作授权、停止、资源收尾和时序诊断。 |
| [geometry](dexmani_real/geometry/) | 坐标变换、运动学、平面拟合与几何采样。 |
| [perception](dexmani_real/perception/) | 场景点云、手部几何、在线物体跟踪与离线 HOI 计算。 |
| [control](dexmani_real/control/) | 关节和末端动作映射、有界 IK，以及 HOME 和标定点动使用的碰撞模型。 |
| [robot](dexmani_real/robot/) | 管理 xArm7 和 XHand 设备进程，提交命令、读取反馈、执行 HOME 和确认停止。 |
| [teleop](dexmani_real/teleop/) | VR 腕部映射、手形重定向、示教控制循环和键盘 Jog。 |
| [deployment](dexmani_real/deployment/) | 编排多轮策略会话、模型推理、动作调度及 DAgger 交接。 |
| [data](dexmani_real/data/) | Raw 录制与读取、HOI 标注读写、按段导出 Zarr。 |
| [replay](dexmani_real/replay/) | 校验选定的历史关节动作段，通过 Robot 顺序回放。 |
| [visualization](dexmani_real/visualization/) | 图像和点云预览、Rerun 展示。 |
| [utils](dexmani_real/utils/) | JSON、YAML 写入与文件原子发布，日志配置，以及控制周期和样本时效计算。 |
| [scripts](scripts/) | 实验、标定、数据处理、模板生成与硬件诊断 CLI。 |

### 仓库资源

[assets/](assets/) 保存随代码分发的机器人模型和静态资源。

- [robots/](assets/robots/) 包含 xArm7 与 XHand 的 URDF、SRDF 和网格，供运动学、碰撞检测和手部点云模板采样使用。
- [pointcloud_template/](assets/pointcloud_template/) 中，`hand/` 保存 XHand 连杆表面点，感知模块用正向运动学生成基座系下的手部点云。`object/` 附带 HOI 示例任务。新实验在各自的任务目录准备物体网格和模板，通过 `--task-dir` 指定。
- [audio/](assets/audio/) 保存遥操作启停、示教保存和 VR 朝向标定等操作的提示音。

## XHand 连接配置

串口模式下，`hand.device_name` 填串口设备路径，默认是 `/dev/ttyUSB0`。使用 EtherCAT 时，将 `hand.comm_type` 设为 `"ethercat"`，并将 `hand.device_name` 设为 Linux 网口名（如 `"enp3s0"`）。设为 `None` 时由 SDK 枚举网口。只发现一个网口时自动使用，发现多个时必须显式指定。

两个模式都用 `hand.device_id` 指定手。它是打开接口后 SDK 通过 `list_hands_id()` 发现的整数 ID，范围为 0–255。EtherCAT 无需配置从站位置。驱动通过 `open_ethercat()` 打开网口，通过 `close_device()` 关闭通信。EtherCAT AL 状态由主站管理，XHand 固件状态接口不用于控制 AL 状态。

XHand SDK 由独立的子进程序列化访问。它以 30 Hz 主动读取反馈，控制进程通过共享内存读取最新样本。每次位置写入携带授权反馈的查询起始时间。Owner 在写入前检查该时间严格晚于最近一次读 CRC，自动重试成功后仍须用新帧授权下一次写入。臂手组合命令先发布机械臂目标，再等待手部 SDK 在原截止时间内应答。应答超时会触发停止并撤销该手部进程的命令权限。强制回收进程时，手部物理停止状态仍需在设备端确认。

单独检查连接时，运行 `python scripts/tools/control_xhand.py --config path/to/experiment.py --read-only` 查看首帧关节、触觉和设备信息。触觉与录制使用相同的 SDK / 255 单位。该脚本独占手部连接，请先关闭正在使用该手的实验进程。

## 实验流程

1. **标定与示教。** 用 `scripts/calibrate_camera.py` 和 `scripts/calibrate_vr_heading.py` 完成相机外参和 VR 朝向标定，再采集示教。
2. **构建训练数据。** 按策略需要补充手物交互（HOI）标注，从 Raw 导出所需的 Zarr 数据。
3. **训练与部署。** 用 Zarr 训练策略，加载训练所得 Checkpoint，根据真机反馈闭环执行。可通过独立 DAgger 入口在同轮中接管并采集人工纠正。[部署与人工干预](docs/policy_deployment.md)
4. **检查与回放。** 可视化检查录制，或选择关节目标完整的连续段进行真机回放。

可用 `python scripts/keyboard_jog.py` 单独进行笛卡尔点动，步长和周期由 `RealConfig.jog` 配置。按 **R** 回位，启用 XHand 时先手后臂。HOME 成功，或因配置、路径、反馈或超时未完成时，只有确认停稳、设备健康且本次授权仍有效，才会重新进入点动待命。**Q** 退出，**Esc** 急停。

以 `pour` 为例，先采集示教，再按训练配置选择导出字段。下例导出关节状态和动作。部署时使用对应训练得到的检查点，回放时将示例路径替换为实际录制目录。

```bash
python scripts/collect_teleop.py pour --episodes-dir episodes
python scripts/export_zarr.py episodes/pour --fields joint_state action --output datasets/pour.zarr
python scripts/run_policy.py /path/to/checkpoint.pt --record-raw --output rollouts/pour
python scripts/run_policy_with_dagger.py /path/to/checkpoint.pt --output interventions/pour
python scripts/replay_episode.py episodes/pour/episode_20261209_150000 --segment 0
```

## 专题文档

- [实验数据](docs/data.md)
- [手部重定向](docs/hand_retargeting.md)
- [物体重建与 HOI](docs/object_reconstruction.md)
- [策略部署](docs/policy_deployment.md)
- [DAgger 人工干预采集](docs/dagger.md)
