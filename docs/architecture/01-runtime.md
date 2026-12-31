# 01　运行架构与实验入口

[全景图](README.md) · 下一篇 [遥操作与运动控制](02-control.md)

[入口清单](#实验入口) · [配置来源](#同名参数在什么阶段生效) · [资源归属](#谁持有资源) · [单轮流程](#一轮怎样开始和结束) · [时钟](#运行时钟) · [退出与追溯](#取消异常与追溯)

要定位一次动作，先确定入口，再确定控制时钟。示教、部署和接管由同一个会话管理。回放和点动复用设备与键盘设施，各自决定何时提交。离线查看和导出直接读取数据文件。

## 实验入口

表中行为指实际运行路径。各脚本的 `--print-config` 都在执行业务逻辑前返回。

| 入口 | 主调用或输入 → 输出 | 设备边界 |
| --- | --- | --- |
| [collect_teleop.py](../../scripts/collect_teleop.py) | `teleop` → VR 专家控制，默认 `rgbd` | 臂手、VR，按需相机 |
| [run_policy.py](../../scripts/run_policy.py) | `policy_rollout` → 策略执行，默认 `none` | 臂手与视觉，`--check` 离线 |
| [run_policy_with_dagger.py](../../scripts/run_policy_with_dagger.py) | `dagger_intervention` → 策略与人工切换，默认 `rgbd`，也支持 `state` | 加载 VR，`--check` 离线 |
| [replay_episode.py](../../scripts/replay_episode.py) | `ReplaySession` 读取 Raw 连续段 | 默认离线，`--execute` 通过起姿检查后直接运动 |
| [keyboard_jog.py](../../scripts/keyboard_jog.py) | [KeyboardTeleoperator](../../dexmani_real/experiments/jog.py) 将按键增量送入 IK | 会驱动机械臂，松键减速保持 |
| [calibrate_camera.py](../../scripts/calibrate_camera.py) | [点动与 ArUco 采样](../../dexmani_real/experiments/camera_calibration.py) → `cameras.json` | 会驱动机械臂，显式禁用 XHand |
| [calibrate_vr_heading.py](../../scripts/calibrate_vr_heading.py) | 头显姿态 → `vr_transform.json` | 接收 VR |
| [calibrate_table_plane.py](../../scripts/calibrate_table_plane.py) | 外参及空桌深度 → `table_plane.json` | 连接相机 |
| [tools/check_xhand.py](../../scripts/tools/check_xhand.py) | 检查关节、电流、触觉与设备信息 | 只读连接手部 |
| [tools/view_realsense.py](../../scripts/tools/view_realsense.py) | 预览图像与点云 | 连接相机 |
| [hoi/prepare_task.py](../../scripts/hoi/prepare_task.py) | `task.json` 与物体资产 → 跟踪网格和模板 | 离线资产准备 |
| [hoi/generate_hand_template.py](../../scripts/hoi/generate_hand_template.py) | 手部网格 → 分段手部模板 | 离线 |
| [hoi/annotate_episodes.py](../../scripts/hoi/annotate_episodes.py) | Raw 与任务目录 → `hoi.h5` | 离线跟踪 |
| [visualize_episode.py](../../scripts/visualize_episode.py) | Raw 或 Zarr → 信息或可视化 | 离线，`--info` 无窗口 |
| [export_zarr.py](../../scripts/export_zarr.py) | Raw 来源、预设和监督类型 → Zarr 与报告 | 离线 |

具体参数、标定顺序与按键见[实验指南](../../scripts/README.md)。`--record none` 只关闭录制，仍会控制真机。

## 配置如何生效

1. [load_config](../../dexmani_real/configs/real.py) 在顶层合并 [defaults.yaml](../../dexmani_real/configs/presets/defaults.yaml) 和 [devices.yaml](../../dexmani_real/configs/presets/devices.yaml)，再将可选的单份 `--config` 递归合并进来。YAML 内的重复键、非字符串键和模型未知字段会被拒绝。
2. `RealConfig` 及各子模型填入稳定默认值，校验组合约束。比如启用手时，联合控制频率上限为 83 Hz，周期必须长于手部提交预算，且不得短于臂伺服周期。
3. [ConfigParser.options](../../dexmani_real/ui/cli.py) 调用入口专用准备函数。[prepare_experiment](../../dexmani_real/experiments/__init__.py) 校验臂手要求、录制模式和时限，展开输出根目录。此时 `--print-config` 可以退出。
4. [ExperimentSession.prepare](../../dexmani_real/experiments/session.py) 根据来源和检查点确定时钟、模态、所需标定与 IK。策略 `--check` 在这里走相同的准入逻辑，接着用合成观测预热。实际运行才建立设备连接，并记录实际采集设置。

例如下面的静态检查能确认两种入口的录制默认值。第二条不读取 `MODEL`，也无法告诉你检查点的真实频率。

```bash
python scripts/collect_teleop.py pnp_apple_banana --print-config
python scripts/run_policy_with_dagger.py MODEL --print-config
```

示教、自主策略和 DAgger 均要求 `hand.enabled=true`。前两者支持 `rgbd`、`state` 和 `none`，DAgger 要求保留录制，只支持前两种。开启录制时 `run.max_duration_s` 必须有限。`--no-tactile` 只能配合 `state` 或 `rgbd`。

`record` 和策略输入共同决定[相机模式](../../dexmani_real/experiments/sensors.py)。保存 RGB-D 或策略需要深度时采 RGB-D。否则 RGB 策略只取彩色，其余关闭相机。`state` 录制不写相机及跟踪流，即使策略在线用到了它们。触觉仅在录制且未指定 `--no-tactile` 时启用。关节、电流、过流告警有独立字段。

### 同名参数在什么阶段生效

| 决策 | 实际取值与核对位置 | 典型影响 |
| --- | --- | --- |
| 一拍多长 | 示教用 `teleop.control_hz`。策略与接管用 `PolicyInfo.control_dt_s`。回放用 Raw 的 `meta.control_hz` | [会话](../../dexmani_real/experiments/session.py)会把实际示教或接管频率写入生效参数，单改示教配置不会改变模型频率 |
| 哪些反馈能证明目标有效 | [Raw 读取器](../../dexmani_real/datasets/raw/reader.py)按本轮 `effective_parameters` 中的臂手反馈时效验收 | 修改导出时的时效配置无法挽回一条提交时就过期的反馈 |
| 标签角度与回放目标是否合规 | `label_targets` 用采集时的限位。[回放预检](../../dexmani_real/experiments/replay.py)用当前臂手限位、速度、工作区与原控制周期 | 同一轮能导出，仍可能在新工位被回放预检拒绝 |
| 哪些源能组成训练观测 | [AlignedRows](../../dexmani_real/datasets/training/samples.py)按导出配置对齐，所需臂反馈频率和相机帧率与 Raw 核对 | 仅把合成 Raw 的相机频率由 30 改为 15，RGB 导出报 `camera fps mismatch`，回放候选区间不变 |
| 哪份几何定义进入模型 | 导出用本轮相机快照、需要时用本轮桌面。部署用现场标定、模板与处理参数，按检查点记录的项目核对 | [处理定义](05-policy.md#训练列怎样变成部署输入)相同仍需核实相机物理安装，软件无法感知支架是否移动 |

**频率要同时满足多条约束。** 启用 XHand 时，[control_period_ns](../../dexmani_real/configs/real.py) 要求频率不超过 83 Hz，周期严格大于手部预算，且不短于臂伺服周期。默认预算 15 ms，臂伺服周期 10 ms。66 Hz 的周期约 15.152 ms，满足这三项。67 Hz 的周期约 14.925 ms，已无法容纳手部预算。这里只演算配置准入，余下时间是否够推理、求解和调度还需实测。

## 谁持有资源

| 生命周期 | 持有者 | 创建与释放 |
| --- | --- | --- |
| 一次交互会话 | [KeyboardSession](../../dexmani_real/experiments/interactive.py) | 创建键盘、`MotionAuthority` 和臂手控制对象。退出时先发停止信号，关闭机器人，再关闭键盘及传感器 |
| 跨轮 | `ExperimentSession` | 复用模型、输入处理、VR 映射器和设备。相机、HOI、VR 由 `SensorWorkers` 按需启动 |
| 单轮 | [Trial](../../dexmani_real/experiments/rollout/episode.py) | 新建时钟、控制段状态、调度器和可选录制器。停机后封存，回收在途预测，确定保存或丢弃 |
| 单个控制段 | `Trial`、[调度器](../../dexmani_real/policies/action_chunking.py)、[遥操作器](../../dexmani_real/teleop/tracking.py) | 保留观测历史、预测窗口、IK 与腕指参考。进入保持时失效 |
| 单个设备连接 | [臂进程](../../dexmani_real/robots/xarm7/process.py)、[手进程](../../dexmani_real/robots/xhand/process.py) | 各自持有 SDK。父进程通过管道、共享信号和缓冲区协调，设备进程执行读写与断开 |

父进程用 [spawn](../../dexmani_real/utils/processes.py) 启动子进程。`start_devices` 先连接臂手并调用 `robot.stop()` 确认待命，再依次启动所需的相机、HOI、VR。相机启动先经单向管道发快照，连续帧走环形缓冲。相机等待首帧上限 15 s，HOI 默认等待就绪 120 s，VR 等待首样本上限 120 s。等待时会检查取消和设备健康。

父进程的模型线程串行推理，场景点云有独立线程，录制线程独占本轮 HDF5 和视频编码器。示教会话另有提示音线程。[键盘监听](../../dexmani_real/ui/keyboard.py)使用 Linux Xorg，按住 V 时会过滤重复按下事件。线程与进程的区别见[拓扑图](README.md#运行时拓扑)。

## 一轮怎样开始和结束

```mermaid
stateDiagram-v2
    state "会话启动" as Starting
    state "停止待命" as Idle
    state "T 或 B 触觉清零" as Zero
    state "H 手动回位" as Home
    state "准备本轮" as Prepare
    state "控制循环" as Active
    state "停机与封存" as Stopping
    state "保存或丢弃" as Finish
    state "关闭会话" as Closing
    [*] --> Starting
    Starting --> Idle: 连接就绪
    Idle --> Zero
    Zero --> Idle
    Zero --> Prepare: B 清零通过
    Idle --> Prepare: B 无需再清零
    Idle --> Home
    Home --> Idle
    Prepare --> Active: 观测和设备就绪
    Active --> Stopping: 停止、超时或故障
    Prepare --> Stopping: 取消或失败
    Stopping --> Finish
    Finish --> Idle: 可继续
    Finish --> Closing: 配额用尽或退出
    Idle --> Closing: 退出
    Starting --> Closing: 启动失败
    Closing --> [*]
```

- **待机**　T 的清零结果仅供紧接的一轮使用，回位、停止或中断会使其失效。B 触发一轮，未清零且需触觉时先自动清零。首次停止按键决定保留还是丢弃，随后退出不会改写该选择。
- **准备**　`Trial.prepare` 先要求停机，按需启动本轮 HOI，等可用观测并准备模型。使用录制器时启动写线程并等待新的反馈。流式模式准备好后再次检查观测，最后在锁内设定 `started_ns` 和过流告警窗口。默认 60 s 时限从此处计算。
- **执行**　`run_control_tick` 在到拍时冻结样本，按 `desired` 走[人工](../../dexmani_real/experiments/rollout/expert.py)或[策略](../../dexmani_real/experiments/rollout/policy.py)分支。拍间仍轮询键盘、反馈、跟踪和停稳。保持与接管发生在同一轮内，详见[控制权切换](05-policy.md#控制权切换)。
- **收尾**　`Trial.run` 的 `finally` 置停止信号，关闭过流告警窗口，调用 `_stop_control` 复核停机并封存录制。`finalize` 在确定 Raw 最终状态前检查后台预测错误。策略轮数默认 20，只计已开始控制的轮次。退出或配额到达时未完成的收尾转入 `close`。

## 运行时钟

[ControlClock](../../dexmani_real/policies/action_chunking.py) 以主机单调时钟排期。令周期为 $P=\operatorname{round}(10^9/f)$ ns，起点为 $t_0$，当前计划拍号为 $k=\lfloor(t-t_0)/P\rfloor$。相同拍号不会再次执行。跨越多拍时记录遗漏并使现有策略窗口失效。

| 时钟 | 默认周期或来源 | 决定什么 |
| --- | --- | --- |
| VR 示教 | 16 Hz，62.5 ms | 腕指联合目标更新，VR 到包独立 |
| 部署及 DAgger 人工段 | 检查点 `control_dt_s` | 预测索引、执行、接管共用一条时间轴 |
| 回放 | Raw 记录频率 | 按原始行号排期，错过期限中止 |
| 键盘点动 | 30 Hz | 按键增量和保持 |
| [机械臂伺服与反馈](../../dexmani_real/robots/xarm7/controller.py) | 100 Hz 与 25 Hz | 同时到期先读反馈。伺服按实际准入时刻安排下一步 |
| [XHand 反馈](../../dexmani_real/robots/xhand/xhand.py) | 30 Hz，读写共享 SDK | 更新关节、电流和可选触觉，逐指数据可有不同来源时间 |
| [RealSense](../../dexmani_real/cameras/realsense.py) | 请求 30 fps | 按帧发布，通道复用时保留原接收时间 |

下面把各路起点假设在 0 ms，展示两个 16 Hz 示教周期内的理想排期。表中数值经过取整，实际启动相位、到包和 SDK 耗时彼此独立。

```text
时间区间                 [0, 62.5) ms           [62.5, 125) ms
控制拍                   0                      62.5
臂反馈                   0, 40                  80, 120
臂伺服                   0, 10, …, 60           70, 80, …, 120
手反馈 / 相机各自排期    0, 33.3                66.7, 100
```

所以 62.5 ms 处看不到 80 ms 的臂反馈。若 IK 完成时已经过 80 ms，提交复核可以使用新反馈，训练观测仍受当拍冻结序号约束。详见[对齐算例](03-perception.md#同一控制拍的四种对齐)。

## 取消、异常与追溯

[MotionAuthority](../../dexmani_real/robots/authority.py) 用 `cancel_epoch` 让已取消操作的旧请求失效。`generation` 属于轮内控制权切换。共享 `stop_signal` 允许准备阶段保持停止，流式提交要求已解除停止且操作仍有效。Esc 另置 `emergency_signal`，SIGTERM 由父进程在服务轮询时转成退出请求。

停止按键有两个处理时刻。监听回调立即处理 S、C、D、Q 或 Esc，随后主线程才从事件队列读取按键。在本轮已登记且保存选择尚未确定时，S、C、D、Q 中最先到达的键决定保存意向，只有 D 请求丢弃。`poll_operator` 对同批事件按 Esc、Q、其他停止键、交接键的次序处理。例如 D 后紧接 Q，退出时仍保留丢弃选择。是否真正写出 Raw 还取决于录制是否开启、有没有控制拍以及写盘结果。

会话退出先处理设备，再关闭场景与模型线程，并补完本轮报告。清理阶段分别收集错误，已进入的阻塞 SDK 调用无法由 Python 立即中断。不要将收到退出请求等同于已停稳。故障证据见[部分提交与停机](06-protocols.md#部分提交与停机)。

| 现场问题 | 先找的证据 |
| --- | --- |
| 启动的相机通道与预想不同 | 部署 `run_config.yaml` 的 `effective_parameters.acquisition` 及检查点输入 |
| 按 B 后没有控制拍 | 清零结果、初始观测、模型预热、流式准备，策略报告中的 `started_utc` |
| 某拍无动作 | Raw `control/ticks` 的 `phase`、`generation`、`skip_reason`，再查对应命令 |
| 示教退出后没有 Raw | 先查录制选项、停止按键、终端的 `Raw` 日志和任务目录下的提交故障旁路文件。纯示教不生成 `session_result.json` 或 `run_config.yaml` |
| 部署退出后没有 Raw | 会话目录已创建时，查 `session_result.json` 中 `episodes[i].raw`、`discard_requested` 和轮内 `errors`，同时检查顶层会话错误。详见[录制结果](04-data.md#一轮记录如何落盘) |
