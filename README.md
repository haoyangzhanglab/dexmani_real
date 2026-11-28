# DexMani Real

面向 xArm7 与 XHand 的真机灵巧操作研究代码。仓库负责 VR 示教采集、训练数据构建、真机策略评估和轨迹回放。配套项目负责策略训练与模型推理。[dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)

## 整体架构

```mermaid
flowchart TD
    camera["RealSense RGB-D"] --> obs["共享观测"]
    vr["VR 腕部与手部输入"] --> obs
    obs --> teleop["遥操作"]
    obs --> policy["策略部署"]
    teleop --> control["动作映射与运动约束"]
    policy --> control
    control --> submit["设备命令提交"]
    submit --> robot["xArm7 + XHand"]
    robot -->|实测反馈| obs
    obs --> raw["Raw 实验记录"]
    submit -->|录制时的已提交目标| raw
    raw --> zarr["Zarr 训练数据"]
    zarr --> train["dexmani_policy 训练"]
    train -->|Checkpoint| policy
    raw --> replay["轨迹回放"]
    replay --> submit
```

遥操作与策略部署复用观测、运动控制和录制流程。关节动作直接给出关节目标，末端动作经局部逆运动学转换为关节目标。Raw 分别保留已提交的目标和设备实测反馈。

脚本解析参数后直接调用对应实验流程：

| 入口 | 主要调用链 |
| --- | --- |
| `collect_teleop.py` | `run_teleop → TeleopLoop`；从 `VRController / ActionMapper` 取得关节目标，交给 `Robot` 提交。 |
| `keyboard_teleop.py` | `KeyboardTeleop → CartesianJog`；`IKSolver` 求解，`Robot` 提交，相机标定复用此点动流程。 |
| `run_policy.py` | `PolicySession → Rollout`；观测交给 `ObservationBuilder / PolicyWorker`，预测目标经 `ActionMapper → Robot` 提交。 |
| `replay_episode.py` | `run_replay → load_trajectory` 校验数据，随后由 `Robot` 按选定连续段重发关节目标。 |
| `export_zarr.py` | `export_zarr → RawReader`；按所选字段转换并写入 Zarr。 |

`Robot` 负责设备反馈和命令提交，组合回位由 [robot/home.py](dexmani_real/robot/home.py) 负责。遥操作与策略流程各自组织试次，共用 `SessionState` 的取消状态、观测读取和 `EpisodeRecorder`。一个操作被停止后，其旧取消计数不能用于新一轮提交。

### 进程与线程

| 执行位置 | 职责 |
| --- | --- |
| 主进程主线程 | 组织试次和动作调度，独占 XHand I/O，决定本段录制的发布或丢弃。 |
| `xarm-owner` 子进程 | 独占机械臂 SDK，执行伺服、反馈采样和停止确认。 |
| 传感与感知子进程 | 按需启动相机、VR、场景点云或 HOI worker，通过共享缓冲发布观测和来源时间。 |
| 键盘监听线程 | 接收按键，登记丢弃意图，锁存停止与急停。 |
| 策略模型线程 | 串行加载、预热、预测和关闭模型，避免推理阻塞主控制循环。 |
| 每段录制线程 | 将观测和已提交目标写入暂存目录，收尾时关闭 Raw 文件。 |

## 实验流程

1. **标定与示教**。标定相机外参与 VR 朝向，遥操作采集 Raw 示教。
2. **构建训练数据**。需要手物交互（HOI）观测时，准备物体模板并对 Raw 进行离线标注。按训练所需的模态导出 Zarr。
3. **训练与评估**。配套项目从 Zarr 训练策略。本仓库按 Checkpoint 构建观测，调度预测动作并进行真机闭环评估。
4. **检查与回放**。通过可视化检查记录，也可选择目标完整的 Raw 连续段，在机器人上重发原始关节目标。

### 安装与入口

在项目环境中，从仓库根目录可编辑安装主项目。以下命令同时安装离线导出所需的正运动学依赖。

```bash
python -m pip install -e '.[geometry]'
```

使用米制 CAD 准备 HOI 任务时，可单独安装 CPU 网格依赖。生成或重算 HOI 标注时，按感知后端说明安装 CUDA 扩展和模型权重。[感知安装](third_party/cordvip_geometry/README.md#跟踪依赖)

```bash
python -m pip install -e './third_party/cordvip_geometry[cloud]'
```

真机操作需在具备对应设备 SDK 的环境中加装 `control` 和 `interactive` 额外依赖。以下命令从仓库根目录运行，路径按实验替换。

| 操作 | 命令 |
| --- | --- |
| 相机 / VR 朝向标定 | `python scripts/calibrate_camera.py` / `python scripts/calibrate_vr_heading.py` |
| 键盘点动 | `python scripts/keyboard_teleop.py` |
| VR 示教 | `python scripts/collect_teleop.py pnp_apple_banana` |
| 导出 RGB 训练数据 | `python scripts/export_zarr.py episodes/pnp_apple_banana --fields rgb joint_state action --output datasets/pnp_apple_banana_rgb.zarr` |
| 策略评估并录制 | `python scripts/run_policy.py checkpoints/latest.pt --record-raw` |
| 检查记录 | `python scripts/visualize_episode.py episodes/pnp_apple_banana/episode_YYYYmmdd_HHMMSS --info` |
| 回放连续段 | `python scripts/replay_episode.py episodes/pnp_apple_banana/episode_YYYYmmdd_HHMMSS --segment 0` |

配置默认来自 [RealConfig](dexmani_real/config/real.py)。需要覆盖时，用可信 Python 文件直接导出 `CONFIG: RealConfig`，通过 `--config experiment.py` 传入。`collect_teleop.py --print-config` 和 `run_policy.py --print-config` 只打印声明配置，不连接设备、读取标定或加载模型；策略的有效执行参数在读取 Checkpoint 后确定。各入口的完整参数见 `--help`，HOI 资产准备与标注见[物体重建与 HOI](docs/object_reconstruction.md)。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| [sensor](dexmani_real/sensor/) / [ipc](dexmani_real/ipc/) | 相机、VR 采集与共享缓冲。 |
| [runtime](dexmani_real/runtime/) | 共用取消状态、键盘输入、观测读取、资源启停及时序诊断。 |
| [robot](dexmani_real/robot/) | 设备驱动、反馈服务、命令提交、停止确认与组合回位。 |
| [control](dexmani_real/control/) | 动作映射、IK 及其提交参考计算、碰撞检查。 |
| [teleop](dexmani_real/teleop/) | VR 重定向、键盘点动和示教录制流程。 |
| [geometry](dexmani_real/geometry/) | 相机几何、运动学、位姿和表面采样。 |
| [perception](dexmani_real/perception/) | 场景与手部点云、HOI 任务模板、跟踪和坐标变换。 |
| [data](dexmani_real/data/) | 记录与读取 Raw，关联 HOI 标注，导出 Zarr。 |
| [deployment](dexmani_real/deployment/) / [replay](dexmani_real/replay/) | 策略观测与推理、单段动作调度、多段评估，或按记录顺序回放关节目标。 |
| [config](dexmani_real/config/) | 组织设备、标定来源与运动约束等实验配置。 |

## 无硬件验证

在已配置 pytest、控制与几何依赖的项目环境中，从仓库根目录运行 `python -m pytest -q --ignore=tests/test_pose_tracking.py`。该命令包含相机/关节观测、HOI 来源与试次隔离的读端检查。装有 CordViP 与 FoundationPose++/Cutie 测试依赖的环境可运行 `python -m pytest -q` 覆盖跟踪后端。三种策略执行模式均检查预测截止前 1 ns、截止时及截止后 1 ns 的邮箱接纳行为。[Phase 0 架构核查与复现命令](docs/phase0-architecture.md)

## 专题文档

- [实验数据](docs/data.md)
- [手部重定向](docs/hand_retargeting.md)
- [物体重建与 HOI](docs/object_reconstruction.md)
- [策略部署](docs/policy_deployment.md)
