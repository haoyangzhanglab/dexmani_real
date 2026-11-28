# DexMani Real

面向 xArm7 与 XHand 的真机灵巧操作研究代码。仓库负责 VR 示教采集、训练数据构建、真机策略评估和轨迹回放。配套项目负责策略训练与模型推理。[dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)

## 实验流程

1. **标定与示教**。标定相机外参与 VR 朝向，遥操作采集 Raw 示教。
2. **构建训练数据**。需要手物交互（HOI）观测时，准备物体模板并对 Raw 进行离线标注。按训练所需的模态导出 Zarr。
3. **训练与评估**。各字段的来源、单位、点序和编解码误差见[模型输入契约](docs/data.md#图像与模型输入)。配套项目从 Zarr 训练策略。本仓库按 Checkpoint 构建观测，调度预测动作并进行真机闭环评估。
4. **检查与回放**。通过可视化检查记录，也可选择目标完整的 Raw 连续段，在机器人上重发原始关节目标。

### 安装与入口

支持在 Linux x86-64 工作树中 editable 安装。保留仓库根目录的 `assets/robots`、`assets/pointcloud_template` 和 `assets/audio`；几何和音频代码按已导入包的位置读取它们。wheel 仅交付 Python 模块及默认标定 JSON。

| 用途 | 环境与依赖 |
|---|---|
| Raw、HDF5、视频和 Zarr | Python ≥3.10，从根目录运行 `python -m pip install -e .`。导出 EEF、指尖或手云时使用 `-e '.[geometry]'`。 |
| 真机实验 | `python -m pip install -e '.[geometry,control,interactive]'`。按启用设备配置 xArm Python SDK、XHand 的 `xhand_controller`、RealSense 的 `pyrealsense2`、VR 的 `hand_tracking_sdk`。带手 VR 的 DexPilot 重定向使用 Torch；音频使用系统的 aplay 或 paplay。 |
| 可视化 | 交互查看安装 `-e '.[geometry,visualization]'`；终端可直接用 `visualize_episode.py --info` 查看 Raw 概要。 |
| 策略 | 训练在配套仓库的 `policy` 环境。部署在 `real_robot` 环境安装实际使用的 `dexmani_policy` 源码和该模型所需依赖。 |
| 可选 HOI | 已有标注可直接读取。米制 CAD 准备与模板采样加装 `python -m pip install -e './third_party/cordvip_geometry[cloud]'`。在线跟踪或重新标注使用 GPU 跟踪环境；从图像生成缺失网格还需重建后端。[后端安装](third_party/cordvip_geometry/README.md) |

从仓库根目录运行以下命令。相机标定包含机械臂点动；带手 VR 启动会在按 B 前执行手部 HOME 并采集手部形态。Replay 在准备和起点检查通过后直接开始重发目标。涉及运动的入口由现场操作者运行。

| 操作 | 命令 |
| --- | --- |
| 相机 / VR 朝向标定 | `python scripts/calibrate_camera.py` / `python scripts/calibrate_vr_heading.py` |
| 键盘点动 | `python scripts/keyboard_teleop.py` |
| VR 示教 | `python scripts/collect_teleop.py pnp_apple_banana` |
| 导出 RGB 训练数据 | `python scripts/export_zarr.py episodes/pnp_apple_banana --fields rgb joint_state action --output datasets/pnp_apple_banana_rgb.zarr` |
| 策略评估并录制 | `python scripts/run_policy.py /path/to/run/checkpoints/latest.pt --record-raw` |
| 检查记录 | `python scripts/visualize_episode.py episodes/pnp_apple_banana/episode_YYYYmmdd_HHMMSS --info` |
| 回放连续段 | `python scripts/replay_episode.py episodes/pnp_apple_banana/episode_YYYYmmdd_HHMMSS --segment 0` |

配置默认来自 [RealConfig](dexmani_real/config/real.py)。需要覆盖时，用可信 Python 文件直接导出 `CONFIG: RealConfig`，通过 `--config experiment.py` 传入。`collect_teleop.py --print-config` 和 `run_policy.py --print-config` 只打印声明配置，不连接设备、读取标定或加载模型；采集入口同时列出本次任务、录制开关、目录、时长、VR 对齐文件、相机标定选项和时序输出路径。策略的有效执行参数在读取 Checkpoint 后确定。各入口的完整参数见 `--help`，HOI 资产准备与标注见[物体重建与 HOI](docs/object_reconstruction.md)。

默认标定位于 `dexmani_real/config/calibration_data/`。相机外参按序列号读取，显式传入 `--camera-calibration` 时文件须包含当前相机。VR 朝向由 `--vr-transform` 指定。去桌面点云所用 `environment.table_plane_path` 的相对路径从仓库根目录解析。相机和 VR 标定命令可用 `--output` 将本次结果保存为独立 JSON。

VR 用 B 开始、S 停止并收尾、D 丢弃、两次 Q 退出。键盘点动用 WASD、方向键和 IJKL，松键制动，R 回位，Q 退出。策略用 B 启动每段，S 停止，Q 结束会话。Esc 锁存软件急停。采集的默认目录为当前工作目录下的 `episodes/<任务>/`，Zarr 导出要求新目标路径。部分示教被拒绝时仍可成功发布其余示教，须检查末尾的 Rejected 数及 Zarr 的 rejected_episodes；全部被拒绝时返回失败。部署启用 `--record-raw` 时默认写入 `rollouts/` 下的新会话目录；只需配置和试次结果时传 `--output DIR`。

### 从示教训练并回到真机

以下示例假定两个工作树位于同一父目录，已用上表命令导出 RGB 示教。训练的任务名须匹配 Raw 的 `task_label`。DP 使用 `joint_state`、`rgb` 和绝对关节动作 `action`。

```bash
DATASET="$(realpath datasets/pnp_apple_banana_rgb.zarr)"
cd ../dexmani_policy
RUN="$PWD/experiments/train/dp/pnp_apple_banana/run01"
bash scripts/training/train.sh dp task_name=pnp_apple_banana "zarr_path=$DATASET" "hydra.run.dir=$RUN"
cd ../dexmani_real
# 在现场确认运动条件后，使用 real_robot 环境
python scripts/run_policy.py "$RUN/checkpoints/latest.pt" --record-raw
```

HOI 实验先准备米制物体网格与固定点序模板，用同一个 `--task-dir` 标注 Raw、核对已有标注及部署模型。导出时选择模型所需的 `hand_pointcloud object_pointcloud joint_state action`。检查 `hoi.h5` 的有效行和保持来源后再训练。[任务资产、命令与覆盖规则](docs/object_reconstruction.md) · [导出字段](docs/data.md#按需导出)

### 实验留档

随实验保存可信配置文件、运行命令、实际使用的相机/VR/桌面标定、手模板，以及所用 checkpoint 或 HOI 任务目录与权重标识。Raw 的 `effective_parameters` 和相机元数据保存采集时的有效值。部署的 `run_config.yaml`、`session_result.json` 与训练目录的配置和 checkpoint 配套保存。

在各实验环境保存 `python -m pip freeze`。对主项目、实际导入的 Policy 和本次启用的感知源码，分别记录 `git rev-parse HEAD` 和 `git status --short`。有本地改动时保存 `git diff --binary HEAD`，另复制实际使用的未跟踪文件。可用 `python -c "import dexmani_policy; print(dexmani_policy.__file__)"` 核对部署解释器选中的工作树。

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
| `run_policy.py` | `PolicySession → Rollout`；`PolicyWorker` 使用观测历史预测，`ActionScheduler` 选择本槽动作及期限，Rollout 经 `ActionMapper → Robot` 提交。 |
| `replay_episode.py` | `run_replay → load_trajectory` 校验数据，随后由 `Robot` 按选定连续段重发关节目标。 |
| `export_zarr.py` | `export_zarr → RawReader`；按所选字段转换并写入 Zarr。 |

### 机器人控制契约

每个会话共用一个 MotionAuthority。Robot 在提交时区分臂邮箱发布、手 SDK 回执和完整提交；臂 owner 用新鲜反馈确认停稳。普通流式控制约束关节参考轨迹，组合 HOME 另做路径碰撞检查。现场碰撞保护和真实跟踪能力须独立验证。[Robot 接口、失败行为及设备副作用](docs/phase0-architecture.md#机器人控制契约)

### 进程与线程

| 执行位置 | 职责 |
| --- | --- |
| 主进程主线程 | 组织试次和动作调度，独占 XHand I/O，决定本段录制的发布或丢弃。 |
| `xarm-owner` 子进程 | 独占机械臂 SDK，执行伺服、反馈采样和停止确认。 |
| 传感与感知子进程 | 按需启动相机、VR、场景点云或 HOI worker，通过共享缓冲发布观测和来源时间。 |
| 键盘监听线程 | 接收按键，登记丢弃意图，锁存停止与急停。 |
| 策略模型线程 | 串行加载、预热、预测和关闭模型，避免推理阻塞主控制循环。 |
| 每段录制线程 | 将观测和已提交目标写入暂存目录，收尾时关闭 Raw 文件。 |

## 核心模块

| 模块 | 职责 |
| --- | --- |
| [sensor](dexmani_real/sensor/) / [ipc](dexmani_real/ipc/) | 相机、VR 采集与共享缓冲。 |
| [runtime](dexmani_real/runtime/) | 共用取消状态、键盘输入、观测读取、资源启停及时序诊断。 |
| [robot](dexmani_real/robot/) | 设备驱动、反馈服务、命令提交、停止确认与组合回位。 |
| [control](dexmani_real/control/) | 动作映射、IK 及其提交参考计算、碰撞检查。 |
| [teleop](dexmani_real/teleop/) | VR 重定向、键盘点动和示教录制流程。 |
| [geometry](dexmani_real/geometry/) | 相机几何、运动学、位姿和表面采样。 |
| [perception](dexmani_real/perception/) | 在线与导出共用的实测关节特征、场景与手部点云，以及 HOI 模板和跟踪。 |
| [data](dexmani_real/data/) | 记录与读取 Raw，关联 HOI 标注，导出 Zarr。 |
| [deployment](dexmani_real/deployment/) / [replay](dexmani_real/replay/) | 策略观测与推理、单段动作调度、多段评估，或按记录顺序回放关节目标。 |
| [config](dexmani_real/config/) | 组织设备、标定来源与运动约束等实验配置。 |

## 无硬件验证

从仓库根目录运行，按本机依赖选择测试范围。基础组使用项目的控制、几何和数据处理依赖，覆盖真实 Ruckig、IK、组合碰撞模型、IPC 及 Raw 文件往返。

```bash
conda activate real_robot
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cross=tests/test_feature_roundtrip.py::test_training_and_runtime_consume_same_file_features

# 基础无硬件组
python -m pytest -q --ignore=tests/test_pose_tracking.py --deselect="$cross"

# 跨仓库 CPU 对照需要 dexmani_policy、Torch 和模型预处理依赖
python -m pytest -q "$cross"

# 可选感知后端组使用 CordViP、Torch、FoundationPose++ 和 Cutie 测试依赖
python -m pytest -q tests/test_pose_tracking.py

# 具备上述全部依赖时运行完整组
python -m pytest -q
```

最终的软件证据、源码身份和现场待测项目见 [Phase 6 最终验收](docs/phase0-architecture.md#phase-6-最终验收)。遥操作与策略部署共用试次准入和录制收尾。各阶段的无硬件验收见[Phase 1 控制契约](docs/phase0-architecture.md#phase-1d-控制契约与验收)、[Phase 2 试次生命周期](docs/phase0-architecture.md#phase-2-试次生命周期)、[Phase 3 动作调度](docs/phase0-architecture.md#phase-3-动作调度)、[Phase 4 特征计算与文件边界](docs/phase0-architecture.md#phase-4-特征计算与文件边界)和[Phase 5 可选感知边界](docs/phase0-architecture.md#phase-5-可选感知边界)。

## 专题文档

- [实验数据](docs/data.md)
- [手部重定向](docs/hand_retargeting.md)
- [物体重建与 HOI](docs/object_reconstruction.md)
- [策略部署](docs/policy_deployment.md)
