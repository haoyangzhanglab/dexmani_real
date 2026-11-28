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
| `run_policy.py` | `PolicySession → Rollout`；`PolicyWorker` 使用观测历史预测，`ActionScheduler` 选择本槽动作及期限，Rollout 经 `ActionMapper → Robot` 提交。 |
| `replay_episode.py` | `run_replay → load_trajectory` 校验数据，随后由 `Robot` 按选定连续段重发关节目标。 |
| `export_zarr.py` | `export_zarr → RawReader`；按所选字段转换并写入 Zarr。 |

### 机器人控制契约

每个会话创建一个 `MotionAuthority`，供键盘、Robot 和 ArmProcess 共享。父进程用同一把锁协调取消代次和准备时清除普通停止。急停先独立锁存。普通停止已置位时仍可为当前代次做准备。恢复前等待上次 SDK 停止并清空邮箱，生命周期请求被普通取消后还须消费其回复。VR 采集与策略会话另由 `SessionState` 管理试次丢弃意图。键盘点动、相机交互标定和 Replay 直接使用运动授权。

| Robot 入口 | 输入、结果与设备副作用 | 停止期间及失败语义 |
| --- | --- | --- |
| `connect()` | 启动臂 owner，连接启用的手，取得首次有效反馈 | 停止或启动代次失效时中断；入口的 finally 负责关闭部分连接。 |
| `check_health()`、`check_motion_allowed()` | 前者轮询臂 owner 及入口提供的外部服务；后者另查普通停止与急停 | 健康检查可在停止时调用。运动检查先传播故障，再报告取消。 |
| `operation_cancelled(epoch, poll_operator)` | 检查设备和服务健康，按需轮询操作员，返回本代操作是否已取消 | 允许在普通停止期间轮询；设备或服务故障直接传播。 |
| `prepare_streaming(epoch)` | 等待 owner 准备伺服并确认停稳，可轮询操作员输入 | 当前代次可从普通停止开始；旧代次、退出或急停拒绝恢复。 |
| `send_action(command, expires_ns, on_failure=…)` | 全部目标先校验，再发布请求的臂邮箱目标、提交请求的手目标、复查健康。成功返回臂发布时间，纯手命令返回 `None` | 流式提交要求运动准入。失败传播原异常；回调收到本次分设备事实。仅完整提交可推进控制参考或形成完整 Raw 动作。 |
| `read_state()`、`service_feedback()`、`read_hand()` | 分别取臂手快照、按期刷新手反馈、主动读手。缓存保留来源时间与逐指触觉时间 | 停止期间可读。反馈服务传播设备或外部服务故障并置位普通停止。缓存的使用方检查来源时效。 |
| `send_hand_home(qpos, deadline_ns, check_abort)` | 检查操作限位及反馈，以 HOME 输出上限写手并返回过流告警 | HOME 在初始停臂后有独立准入，使用原 HOME 期限和传入的取消检查。 |
| `hold_hand(check_abort=…)` | 用新鲜实测位置和待确认的输出上限提交保持，返回是否及时确认 | 停止期间可用；缺少有效姿态可返回 False。SDK 或截止失败传播异常。 |
| `calibrate_tactile(no_contact=…, cancel_epoch=…, poll_operator=…)` | 在无接触确认及停稳后调用手部校准，返回驱动结果，随后清触觉缓存 | 校准条件或残差不合格返回 False。取消、停稳失败及设备错误传播至调用方。 |
| `stop(hold_hand=…, service=…)`、`service_idle()` | stop 置位后按需保持手，再等待臂停稳。空闲服务处理未完成的停止并刷新反馈 | 可在停止期间重复调用；臂停稳未确认、应做的手保持未确认均报告失败。 |
| `close()` | 置位停止，确认臂停稳，按需保持手，回收臂 owner 和管道，最后断开手 | 只复用本停止周期内仍新鲜的停稳结果。无法取得有效确认时继续清理并报告失败；释放失败的句柄可重试。 |

臂目标从邮箱进入 owner 的 Ruckig 轨迹和 Servo 循环。取邮箱锁后检查绝对单调时钟期限，owner 在轨迹计算与 SDK 写入边界检查目标期限、停止和反馈时效。停止请求经 SDK 处理后，还须用连续新鲜反馈检查速度、位置漂移与驻留时间。组合 HOME 另做初始停稳、手部低输出回位和过流检查、臂路径碰撞检查、实测到位与最终停止。[HOME 实现](dexmani_real/robot/home.py)

手部首次提交与 CRC 重试使用同一绝对期限，并受用于提交的反馈有效期限制。主线程在每次 SDK 调用边界登记写入，保存返回码和返回时间，只有按时完成回执处理才确认。写前拒绝保留已有保持和刷新义务；写入后交付未知则须刷新反馈，并按该写入的输出上限保持。独立 XHand 诊断也从实际写入尝试开始承担保持义务。手部保持成功只确认一次位置写入回执。释放手部连接后清空反馈缓存，下一次连接从新设备首帧开始积累逐指触觉。最近一次普通命令及其序号由 Robot 持有，录制方通过失败回调保存 Sidecar。[提交失败记录](docs/data.md#提交失败记录)

显式 `hold_hand()` 一经请求就承担保持义务。即使在首次写前取消，下次 stop 仍会尝试保持。PREPARE、Arm HOME 与停止的实测驻留都要求连续有效的关节反馈；从前一查询起点到本次查询完成达到反馈时效上限即中止确认。

Joint 策略裁剪臂目标并拒绝越界手目标；EEF 策略和 VR 限制基座系末端位置并由局部 IK 验收；Replay 逐行拒绝越界的原始绝对目标。普通流式臂控制约束关节参考轨迹，没有在线几何避碰。HOME 对组合模型沿规划曲线采样，交互标定只检查固定 HOME 手型下的候选点。控制器碰撞灵敏度为 `None` 时保留现场设置，显式 `0` 关闭对应检测。SDK 回执、参考轨迹与机械跟踪需分别记录。[各入口约束、证据及真机验收表](docs/phase0-architecture.md#phase-1d-控制契约与验收)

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
3. **训练与评估**。各字段的来源、单位、点序和编解码误差见[模型输入契约](docs/data.md#图像与模型输入)。配套项目从 Zarr 训练策略。本仓库按 Checkpoint 构建观测，调度预测动作并进行真机闭环评估。
4. **检查与回放**。通过可视化检查记录，也可选择目标完整的 Raw 连续段，在机器人上重发原始关节目标。

### 安装与入口

在项目环境中，从仓库根目录可编辑安装主项目。以下命令同时安装离线导出所需的正运动学依赖。

```bash
python -m pip install -e '.[geometry]'
```

已有 HOI 标注的读取、复用校验和导出只需主项目的数据依赖。使用米制 CAD 准备网格、采样模板时，加装下列 CPU 网格依赖。在线跟踪或离线重算标注需要 GPU 跟踪环境；从参考图生成缺失网格还需要 Hunyuan3D。[感知安装](third_party/cordvip_geometry/README.md#跟踪依赖)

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

遥操作与策略部署共用试次准入和录制收尾。各阶段的无硬件验收见[Phase 1 控制契约](docs/phase0-architecture.md#phase-1d-控制契约与验收)、[Phase 2 试次生命周期](docs/phase0-architecture.md#phase-2-试次生命周期)、[Phase 3 动作调度](docs/phase0-architecture.md#phase-3-动作调度)、[Phase 4 特征计算与文件边界](docs/phase0-architecture.md#phase-4-特征计算与文件边界)和[Phase 5 可选感知边界](docs/phase0-architecture.md#phase-5-可选感知边界)。

## 专题文档

- [实验数据](docs/data.md)
- [手部重定向](docs/hand_retargeting.md)
- [物体重建与 HOI](docs/object_reconstruction.md)
- [策略部署](docs/policy_deployment.md)
