# DexMani Real · Phase 0 行为基线

本报告记录基准 `1294effef1fc31b4854758bc5b6b554cb3c26019` 的审查结果和 Phase 0 的无硬件测试。下文六项预测期限失败已在 Phase 1A 修复。当前的邮箱、伺服和 XHand 提交规则见[策略部署](policy_deployment.md#动作序列接续)。

## 后续阶段的无硬件复核

下文 A–F 保留 Phase 0 当时的代码路径、失败项和修复建议。Phase 1A 已将预测期限传至邮箱、活跃目标、SDK 提交与 XHand CRC 重试，并补齐 HOME 提交前检查。对 `9ffc75d46690a2429b77f4a459f6ac82b615cb43` 独立复跑后，再在该基线上验证 Phase 1B 的提交及失败持久化。

| 测试组 | Phase 1A 通过 | Phase 1B 通过 |
|---|---:|---:|
| Policy rollout、Robot commands、xArm stop | 80 | 95 |
| CLI、runtime、试次意图与策略启动 | 58 | 62 |
| Recorder、数据导出与模型观测 | 44 | 48 |
| 跟踪后端 | 20 | 20 |
| 默认入口独立完整复跑 | **202** | **225** |

两次完整运行均为 0 失败、0 跳过。环境为 Linux x86-64、Conda `real_robot`、Python 3.10.20、pytest 9.1.1、NumPy 1.26.4、Ruckig 0.17.3、h5py 3.16.0，使用下文 D 的 pytest 环境变量与参数。Ruff 0.16.8 在两阶段的修改文件中均报告 XHand 断开清理的三处既有 BLE001；已与 `9ae13a2` 逐项核对。Phase 1B 复核还对生产代码及脚本运行了 mypy（含未标注函数体，94 个文件通过），离线构建 wheel 并逐文件核对了 82 个包内模块与标定文件。验证使用模拟 SDK、真实邮箱和文件输出，物理运动与停稳仍需真机测量。[提交失败记录](data.md#提交失败记录)

## A. 实际调用链及所有权

```mermaid
flowchart TD
    V[VR worker] --> R[SensorChannels / SharedRing]
    C[RealSense worker] --> R
    R --> P[按需启动的场景点云或 HOI worker]
    P --> R
    R --> O[runtime.read_observation]
    AR[xarm-owner 单进程 / Ruckig / xArm SDK] -->|反馈快照| O
    XH[主线程 XHand I/O 与反馈缓存] -->|关节及逐指触觉| O
    O --> T[run_teleop / TeleopLoop]
    T --> VM[VRController / 手重定向 / ActionMapper]
    VM --> B[Robot.send_action]
    K[KeyboardTeleop / CartesianJog / IKSolver] --> B
    O --> S[PolicySession / Rollout]
    S -->|投影与观测历史| M[PolicyWorker 单线程 / ObservationBuilder.build / dexmani_policy]
    M -->|预测序列| Q[Rollout 选槽、接续、检查期限]
    Q --> AM[ActionMapper / RobotCommand]
    AM --> B
    B -->|先发布臂邮箱| AR
    B -->|随后提交手目标| XH
    T --> W[EpisodeRecorder / writer 线程]
    S --> W
    W --> RAW[暂存 Raw / 收尾发布]
    RAW --> RR[RawReader]
    RR --> Z[export_zarr / 分段派生训练特征 / 暂存发布]
    RR --> RP[run_replay 中 load_trajectory 校验连续段]
    RP --> B
```

| 入口 | 实际执行边界 |
|---|---|
| VR / 键盘 | `scripts/collect_teleop.py → run_teleop → TeleopLoop`。有效腕部与手部观测形成候选目标，提交成功后更新控制参考。键盘单独由 `scripts/keyboard_teleop.py → KeyboardTeleop → CartesianJog` 点动，可发仅含臂目标或 hold 的命令。[VR 提交](../dexmani_real/teleop/loop.py#L473) · [点动](../dexmani_real/teleop/keyboard.py#L246) |
| Policy | `scripts/run_policy.py → PolicySession → Rollout`。会话管理设备、模型与试次；每段拥有历史、预测窗口和游标。策略线程串行预热、预测、关闭；主线程轮询就绪结果。joint 路径检查关节目标，eef 路径还要做 IK。HOI 暂停清空历史、动作及 IK 参考。[准备](../dexmani_real/deployment/session.py#L208) · [模型线程](../dexmani_real/deployment/inference.py#L18) · [动作转换](../dexmani_real/deployment/rollout.py#L517) |
| Replay / HOME | `scripts/replay_episode.py → run_replay → load_trajectory` 先校验 Raw 段与限位，再连接设备、检查起点差、逐行提交。播放末尾停稳后留驻，操作者可另行选择 HOME。组合回位经碰撞检查及独立取消流程。[回放](../dexmani_real/replay/run.py#L42) · [起点校验](../dexmani_real/replay/run.py#L93) · [HOME](../dexmani_real/robot/home.py#L10) |
| Data | `EpisodeRecorder.append → RawWriter → finish → publish`。Raw 分列存储实测状态与完整提交目标。Teleop 记录成功提交行，Policy 在等待预测时可写无新目标的行。`scripts/export_zarr.py → export_zarr → RawReader` 在每段内以最近完整目标填充，缺目标的段首取该行实测值；Replay 要求所选段的每行目标完整。[编码](../dexmani_real/data/raw.py#L104) · [分段填充](../dexmani_real/data/export.py#L293) · [原始目标回放](../dexmani_real/replay/trajectory.py#L33) |

相机使用生产者首次接收各通道帧的主机单调时刻，组合帧取较早值。VR 保留接收时间与序列；臂、手使用主动查询起点，触觉缓存保留逐指最后有效的查询时间，Raw 记录每类触觉最老来源时间。控制 tick 与观测组装另有时间列。当前证据支持主机时钟上的新鲜度判断，硬件曝光与多设备同步误差仍未知。[相机](../dexmani_real/sensor/realsense.py#L151) · [VR](../dexmani_real/sensor/vr.py#L234) · [臂](../dexmani_real/robot/xarm7/worker.py#L74) · [手](../dexmani_real/robot/xhand/driver.py#L440) · [Raw 时间编码](../dexmani_real/data/raw.py#L123)

关节列按 xArm 7 轴与 XHand SDK 12 轴顺序存储，单位 rad；Raw 目标保留 float64，Canonical 的 joint_state 与 action 为 19 维 float32。末端位姿编码为 XYZ 加列序 rot6d。相机深度保留 uint16 计数与每计数米数，点云按相机尺度转换为米，再变换至 xArm 基座系。在线与离线对照使用同一快照比较字段、shape、dtype 与逐元素数值；该测试没有覆盖真实 checkpoint 内部的后续归一化。[动作与状态](../dexmani_real/data/export.py#L224) · [位姿编码](../dexmani_real/geometry/pose.py#L95) · [点云](../dexmani_real/perception/pointcloud.py#L124)

取消代次阻止旧试次在普通 stop 清除后再次提交；急停信号独立锁存。Robot.stop 首先置位停止，主进程在需要时提交手部保持，臂 owner 另行处理 SDK 停止并以连续新鲜反馈的速度、位置漂移及驻留时长确认停稳。XHand hold 以新鲜实测位置为目标并检查写入回执。对手指的后续静止状态，当前接口没有等价的驻留测量。[取消状态](../dexmani_real/runtime/state.py#L44) · [Robot.stop](../dexmani_real/robot/system.py#L408) · [臂停稳条件](../dexmani_real/robot/xarm7/worker.py#L125) · [手部保持](../dexmani_real/robot/xhand/driver.py#L560)

## B. 架构问题与假设裁决

| 问题 | 文件及行号 | 证据 | 影响 | 建议 | 优先级 |
|---|---|---|---|---|---|
| 已复现：预测期限在提交边界丢失 | [rollout.py:684](../dexmani_real/deployment/rollout.py#L684) · [protocol.py:73](../dexmani_real/robot/xarm7/protocol.py#L73) | 三种模式在映射后检查计划，再传递独立的两秒租期。选取动作后推进模拟时钟，真实邮箱在预测截止时和截止后 1 ns 均接纳 | 旧目标可能首次进入 owner 执行链。测试观测到邮箱发布，未观察机械运动 | 首个独立修复见 E | 高 |
| 已复现：部分提交无法从常规录制结果还原 | [system.py:286](../dexmani_real/robot/system.py#L286) · [loop.py:563](../dexmani_real/teleop/loop.py#L563) · [rollout.py:687](../dexmani_real/deployment/rollout.py#L687) | 手写入前超时、手回执未知、双设备提交后服务检查失败均能发生在臂发布后；Robot 锁存停止并传播原错。调用方仅在正常返回后取得臂发布时间。手回执未知的测试中，两类调用方都未追加完整 Raw 行 | 终段原因可见，最后一次分设备目标及提交阶段缺少常规记录。可选 timing 能补充臂发布证据 | 单独设计故障记录，分别保留臂发布、手写入前拒绝、手结果未知和已获手回执。训练与回放继续只消费完整动作 | 高 |
| 已确认：基准提交删除项目测试 | Git `7bb6c4f → 1294eff` 的 `tests/` | 同一次提交删除九个文件。原用例直接对当前代码运行，121 通过、9 失败 | 仅检出基准无法重跑已有实验保障 | 本阶段恢复并适配，见 D | 高，已建立基线 |
| 已确认：Recorder 收尾协议重复 | [loop.py:156](../dexmani_real/teleop/loop.py#L156) · [rollout.py:170](../dexmani_real/deployment/rollout.py#L170) | 两处冻结 discard、轮询 finish、读 writer_pending、释放 recorder、传播首错 | 超时或部分关闭的处置需要成对维护 | Phase 2 首选合并此协议，Teleop 声音和 Policy 结果归属各自业务 | 中 |
| 已确认耦合；移出服务检查的安全性待验证 | [system.py:88](../dexmani_real/robot/system.py#L88) · [xhand/driver.py:515](../dexmani_real/robot/xhand/driver.py#L515) · [replay/run.py:84](../dexmani_real/replay/run.py#L84) | Robot 接收会话健康回调，臂发布前、手写入及 CRC 重试时均可中止。runtime 使用设备异常和反馈，Robot 也读取会话信号 | 仅上移至 tick 开头会扩大副作用之间的故障响应窗口 | Phase 1 另项核实最晚中断点；现阶段保留回调 | 中 |
| 已确认：调度、HOI 恢复和录制共享 Rollout 状态 | [rollout.py:421](../dexmani_real/deployment/rollout.py#L421) · [rollout.py:569](../dexmani_real/deployment/rollout.py#L569) · [rollout.py:651](../dexmani_real/deployment/rollout.py#L651) | 接续依赖时钟与提交进度，恢复还涉及物理 hold、观测准入、Raw 分段 | 测接续必须组装试次对象；直接拆开容易错算 RTC 进度 | Phase 3 以选中动作、已提交步数、过期和清空为边界提取调度 | 中 |
| 已核查：普通策略强制依赖 HOI 的假设未成立 | [session.py:227](../dexmani_real/deployment/session.py#L227) · [session.py:332](../dexmani_real/deployment/session.py#L332) · [runtime/observation.py:144](../dexmani_real/runtime/observation.py#L144) | 屏蔽 CordViP 模块且不提供 task_dir，joint/RGB 模拟 checkpoint 均完成资源准备。worker 启动有 needs.hoi 条件 | 通用流程仍含 HOI 分支，试次隔离有独立行为价值 | 保留按需启动与旧结果过滤，Phase 5 再收拢恢复逻辑 | 低 |

## C. 复杂度与规则

| 模块 | 必要复杂度 | 重复复杂度 | 建议 |
|---|---|---|---|
| robot / control | 单 owner、覆盖邮箱、主线程独占 XHand、Ruckig、限位、反馈年龄、停止确认 | 各调用方对组合提交成功后的处理相似，故障状态表达不足 | 保护 SDK 边界和原异常，设备确认、目标发布与实测值分别表达 |
| runtime / teleop / deployment | 键盘异步锁存、取消代次、急停、discard 冻结、在途资源关闭 | 共同的录制收尾；启动和运行准入仅部分相同 | 合并前先对照收尾断言；保留 VR 锚点和 checkpoint 预热各自的启动时序 |
| deployment / perception | Sync 按成功提交推进，Async 按槽偏移，RTC 按提交进度接续；共享观测、HOI 请求边界与来源新鲜度 | HOI 暂停同时操作调度、历史和录制状态 | 先固定接续与恢复行为，再隔离可选 baseline |
| data / observation | 段边界、来源时钟、独立写线程、暂存发布、拒绝坏 episode | 在线与离线分支均需维护字段语义，尚无证据表明应全部合并 | 以同输入的 dtype、shape、数值对照保护几何、触觉及相机预处理 |

基准版 `AGENTS.md` 的原地修改是偏好；同版也允许必要的结构调整、真实风险校验和资源释放。缓存目录规则属于工具设置。Git 差异不能证明这些条款导致历史测试被删。用户当前版本明确支持行为测试与必要重构，本次保留已有编辑。

## D. 可重复测试基线

本地 `real_robot` 环境为 Python 3.10.20、pytest 9.1.1、NumPy 1.26.4、Ruckig 0.17.3、h5py 3.16.0、PyAV 17.1.0、Zarr 2.18.3、Pinocchio 2.7.0、fpsample 0.3.3。可选感知组使用仓库的 CordViP 源码、本地 FoundationPose++/Cutie 代码及 Torch 2.4.1+cu124；本次验证使用合成输入与替身。模型预测、SDK、键盘和传感采集均未连接真实设备或模型服务。

| 来源与处置 | 实际验证内容 |
|---|---|
| `7bb6c4f` 恢复 `test_cli_shutdown`、`test_trial_intent`、`test_recorder` | CLI 后台超时的退出条件，停止/丢弃锁存，writer 成功、空段、丢弃、截断、写满、发布失败与首错保留 |
| 恢复并扩充 `test_runtime`、`test_policy_startup`、`test_policy_rollout` | 设备或监听器失效、关闭中断、预热准入、同步/异步/RTC 接续、清 stop 后旧计划仍被拒绝；覆盖普通策略无 HOI 准备、真实 Robot 提交的邮箱期限、停止后晚到预测的回收、臂手部分提交后的录制与收尾前的 RTC 游标及 IK 参考 |
| 恢复并扩充 `test_data_export`、`test_policy_observations` | Raw → Zarr 整段回滚、输出写失败、段内补动作；同输入、各字段组合的在线离线数值对照。新增 Replay 只读取所选段原始目标、缓存延迟后的 Raw 来源时间检查与无需跟踪后端的 HOI 读端隔离测试 |
| 适配 `test_pose_tracking` | 历史试跑的九个失败均出在旧夹具：七个缺少对象状态表、一个按字符串调用批量掩码 API、一个返回 tuple。适配后继续检查候选拒绝、掩码、健康对象隔离、恢复及跨 episode 发布；后端组 20 项均通过 |
| 据 `36861b6:tests/test_xarm_stop.py` 移植停稳场景，新建 `test_robot_commands` 和共享设备夹具 | 模拟 SDK 连接真实控制逻辑、Pipe 与邮箱。验证关节限位、命令复制、覆盖、取消后清空、停稳驻留、位置漂移、速度超限、陈旧反馈、回复丢失、断连错误、XHand hold 及时与迟到回执及三类部分提交（分别从刚连接与保持成功的设备状态开始） |

从仓库根目录激活现有 `real_robot` 环境后运行。pytest 默认收集目录设为 `tests`，避免把本机第三方源码树中的上游测试计入基线。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider --tb=line tests/test_{cli_shutdown,runtime,trial_intent,policy_startup,policy_rollout,robot_commands,xarm_stop}.py
python -m pytest -q -p no:cacheprovider --tb=line tests/test_{recorder,data_export,policy_observations}.py
python -m pytest -q -p no:cacheprovider --tb=line tests/test_pose_tracking.py
python -m pytest -q -p no:cacheprovider --tb=line
```

| 组 | 收集 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|---:|
| 核心控制、策略、生命周期、CLI | 114 | 108 | 6 | 0 |
| 离线数据、在线/离线对照与 HOI 读端 | 44 | 44 | 0 | 0 |
| 可选跟踪后端与 HOI worker | 20 | 20 | 0 | 0 |
| 默认入口完整复跑 | **178** | **172** | **6** | **0** |

屏蔽 `cordvip_geometry` 导入并排除跟踪后端测试文件后，普通入口的 158 项仍可收集，152 项通过，仅余同一组六项期限失败。测试目录通过 Ruff。对生产代码、脚本和测试运行 Ruff，另有七处既有的宽泛异常捕获（BLE001）。mypy 默认函数体检查覆盖范围下，106 个文件未报错，未标注函数体未作完整类型检查。离线 wheel 构建通过，并核对了包内 Python 源文件和标定 JSON。

六个失败来自同一个行为测试 `test_prediction_deadline_at_mailbox`。模拟时钟在最后一次计划检查后推进，预测截止于 1,000,001,000 ns，邮箱收到的期限为 3,000,000,000 ns。截止前 1 ns 的三项均通过，恰好截止和晚 1 ns 的六项均观察到邮箱接纳。设备提交边界应抛出的 `CommandExpired` 未发生，pytest 返回 1。这六项保留为下一阶段的验收断言。

部分提交用例运行通过表示成功复现当前故障处置。臂发布后手写前拒绝、回执未知，以及收到手回执后服务故障，均可锁存停止并保留原异常。手部回执未知时要求刷新反馈；Teleop 没有推进控制参考，RTC 没有将该步作为完整提交记录。以上证据止于主机软件边界。

## E. Phase 1 首个独立任务与验收

在 [deployment/rollout.py:687](../dexmani_real/deployment/rollout.py#L687) 对模型动作使用 `min(plan.deadline_ns, now + COMMAND_LEASE_NS)`。复用 [Robot.send_action](../dexmani_real/robot/system.py#L272)、[ArmChannels.publish_goal](../dexmani_real/robot/xarm7/protocol.py#L73) 和 [owner 伺服前检查](../dexmani_real/robot/xarm7/worker.py#L308)。对端已接受绝对单调时钟期限，这个问题可在现有接口内修正。

| 风险 | 独立验收条件 |
|---|---|
| 最后一个合法目标的活跃租期也会缩短，可能改变接续时的停止行为 | 三模式均准许截止前发布、拒绝等于或超过截止的首次发布；固定动作序列验证及时接续和晚到预测。owner 遇到新有效目标可接续，仅有过期目标时停止 |
| 臂发布后手部重试跨过期限 | 模拟手 SDK 发送前超时、CRC 重试或迟到回执。验证无过期重发、未知结果触发刷新、原错可见、停止锁存，不追加完整 Raw 目标或推进提交游标 |
| 把安全边界修改误扩展到其他业务 | 回归 Teleop、Replay、键盘 hold、会话取消、观测与导出；完整测试基线修复后复跑。部分提交的结构化故障记录独立审查 |

### 待人工评估的硬件项目

| 目的 | 建议操作范围 | 风险与当前验证限制 |
|---|---|---|
| 量化 xArm 软件停止、急停请求和机械停稳的时间差 | 后续获准后，在受限空载动作内分别采集停止请求、控制器回执和连续速度/位置反馈 | 真实制动距离与控制器上报延迟未知；软件急停锁存仅验证到 SDK 边界 |
| 验证 XHand 保持和臂手不同步窗口 | 后续专项试验先用无接触姿态对照保持回执与后续位置反馈，分别记录臂发布时间和设备反馈 | 回执不能证明指节静止；可能残留运动或夹持，不在真实操作中刻意制造通信故障 |
| 核实传感同步与推理时延 | 先做被动采集，对照来源帧、接收时间和重复读取；再对真实 checkpoint 单独验证输入、延迟及过期分布 | 合成数据验证了字段语义，未测相机曝光时刻、硬件时钟偏移、真实推理或 GPU 跟踪性能 |

## F. 审查结论

基准最严重的三项依次为预测期限在设备提交边界丢失、部分提交的最后一次设备副作用难以追溯、历史回归门槛随测试目录被删除。第三项已在本工作树建立可运行基线，前两项保留供人工审查。优先可合并的是录制收尾协议。单 owner、Ruckig、SharedRing、来源时间、独立推理、取消代次、臂的实测停稳与可追溯发布具有明确的运行职责。
