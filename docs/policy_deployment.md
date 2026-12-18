# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 根据最近几拍观测预测一段动作，DexMani Real 决定每拍执行哪一步。要在运行中用 VR 纠正策略，使用 [DAgger 入口](dagger.md)。

## 启动评估

先完成[真机准备](../README.md#标定与真机准备)。部署需要 xArm7 和 XHand 反馈，其他设备取决于检查点的[观测字段](data.md#字段与单位)和录制选项。

| 需求 | 现场条件 |
| --- | --- |
| 关节、末端与指尖状态 | 由实测关节角得到。只用这些字段且不录制时无需相机 |
| 触觉 | 核对触觉通道和校准条件，保持与训练数据一致 |
| `hand_pointcloud` | 使用与训练一致的手部模型和模板，由实测关节角生成 |
| `rgb`、相机参数或 Raw 录制 | RealSense。输入 `camera_extrinsic` 还需要相机外参 |
| `point_cloud` | RGB-D、外参、裁剪、滤波和采样参数。默认去桌面需要桌面标定 |
| `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

[预检](../dexmani_real/deploy/preflight.py)在连接设备前核对动作维度、控制周期和点云配置。场景点云要求检查点包含米制单位和处理配置，物体点云要求模板摘要、物体顺序和点数匹配。两种点云不能同时作为在线输入。`depth` 仅支持离线导出。

**以下命令会连接真机。** `policy` 可以是可信检查点或含 `checkpoints/latest.pt` 的实验目录。只查看声明值时运行 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

默认使用 `cuda:0`，最多 20 轮，每轮 60 秒。`--max-duration none` 取消时限。加 `--record-raw` 保存[自主轨迹](data.md#raw-录制)。省略 `--output` 时，启用录制会写入 `rollouts/session_*`，否则只在终端报告。

## 操作一轮

1. 待命时检查场景和姿态。**H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 等待观测就绪。模型仅首次预热，每轮进入控制后开始计时。
3. **S** 或 **C** 结束本轮并保存已启用的录制。**D** 丢弃本轮录制，保留评估结果。
4. 按一次 **Q** 保存退出，**Esc** 请求软件急停。

## 从观测到动作

```mermaid
flowchart LR
    Tick["每拍采样"] --> History["观测历史"]
    History -->|按需| Model["模型推理"]
    Model -->|动作序列| Plan["动作调度"]
    Tick -->|推进控制拍| Plan
    Plan -->|选取一步| Act["解码与提交"]
    Act -->|后续实测反馈| Tick
```

- **组帧。** [PolicyInputs](../dexmani_real/deploy/inputs.py) 按检查点选取字段，用最近 `n_obs_steps` 拍构成观测历史。各来源保留自己的采样或接收时间。每轮开始、跳拍或进入保持时清空历史，历史不足时重复新段首帧。
- **预测与选择。** [模型线程](../dexmani_real/deploy/model_interface.py)使用发起预测时的历史。[调度器](../dexmani_real/deploy/scheduler.py)根据控制拍和剩余动作决定何时预取、切换或等待。切换控制权后，旧预测不能再驱动机器人。
- **解码与提交。** [解码器](../dexmani_real/deploy/actions.py)接受两种绝对目标。`action` 直接给出 19 个关节角。`action_ee` 的前 9 维给出末端位姿，经逆运动学求出臂关节角，再拼接后 12 维手部目标。[控制循环](../dexmani_real/deploy/rollout.py)在提交前复核反馈和动作时限。

**按请求找模型输入，按提交拍找执行记录。** 同拍的模型和自主录制共用臂手实测。场景点云和物体点云都携带生成它们的相机序号。模型需要 RGB 时使用配套彩色图，自主录制使用这份 RGB-D。物体跟踪可以沿用本次请求下最近的完整结果，来源时间不刷新。记录动作的拍可能晚于发起预测的拍，不能按动作行倒推模型历史。

只加 `--output` 即可记录时序，不额外打开深度或触觉。`--record-raw` 启用 RGB-D 和两路触觉。模型依赖的触觉要求五指有效，录制附带的触觉缺测按[缺失标记](data.md#raw-录制)保存。纯 RGB 按彩色帧首次接收时间计龄，录制按较早的 RGB-D 分量计龄。论文对照请固定录制开关，核对 `run_config.yaml` 中的 `effective_parameters.acquisition`。

自主录制时，若物体跟踪停留在旧图像上，程序会另外检查实时相机。相机仍在更新就保持等待新跟踪结果，清空旧预测并在恢复后另起一段。实时 RGB 或深度确实过期会截断录制并结束本轮。

## 执行模式

模型每次预测 `future_steps` 步，调度器最多执行其中的 `action_steps` 步。`prefetch_steps` 指最多提前多少步请求下一段。[执行配置](../dexmani_real/configs/deploy.py)中的控制周期 `control_dt_s` 和 `action_steps` 默认取自检查点。

显式覆盖控制周期时，预检会提示训练和部署的周期差异。训练周期保存在 `effective_parameters.policy.control_dt_s`，实际周期保存在 `effective_parameters.execution.control_dt_s`。导出、开环和部署按同一相对容差 `1e-6` 比较周期。

| 模式 | 预取步数 | 新序列从哪里开始执行 |
| --- | --- | --- |
| `sync`（默认） | 不填 | 序列用完才请求。在本拍等到结果且时间足够就提交首步，慢模型跨拍等待，不重复发请求 |
| `async` | 必填 | 按发起预测后经过的控制拍数选取动作。跨拍的动作会跳过 |
| `rtc` | 默认 1 | 以旧序列剩余动作为预测前缀，按预测期间实际完整提交的策略步数衔接 |

**跳拍示例。** 设 `action_steps=3`、`prefetch_steps=2`、`future_steps=10`。第 0 拍请求序列 A，第 2 拍预取序列 B，两次推理均在下一拍前返回。A1 表示序列 A 的第 1 步。

| 模式 | 第 1 拍 | 第 2 拍 | 第 3 拍 | 第 4 拍 | 第 5 拍 |
| --- | --- | --- | --- | --- | --- |
| `async` | A2 | A3 | 跳过 | B3 | B4 |
| `rtc` | A1 | A2 | 跳过 | A3 | B3 |

Async 从请求拍开始计时，第 1 拍时 A1 已过期。RTC 只在完整提交后推进，跳拍后仍要执行 A3。

将下例保存为 `experiment.py`，启动时加 `--config experiment.py`。已有现场配置时只修改 `execution`，保留其余设备和感知参数。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

Async 和 RTC 要求 `future_steps ≥ 3`，预取范围为 1 到 `min(action_steps, future_steps - 2)`。提前预测给推理留出时间，也可能增大观测到提交的延迟。RTC 需要模型支持。做引导消融时固定 `mode="rtc"` 和预取步数，只将 `rtc_guidance_cap` 从默认 `10.0` 改为 `0.0`。

启动预测前先检查最早执行拍能否留足手部提交时间。同步模式最早在本拍执行，异步和 RTC 最早在下一拍执行。若预取会使首步超龄，先执行仍有效的旧动作，用下一拍的新观测再试。例如在 16 Hz 下，来源已滞后 120 ms，提前两拍再加 15 ms 提交预留共 260 ms，超过默认 250 ms。调度器会推迟预取。旧窗口用尽且没有可接续的预测时，先保持再恢复。

### 提交时限与动作连续性

1. **先看预测还可不可以用。** `execution.max_prediction_age_s` 暂定 0.25 s。从最新观测行中实际参与模型的最早来源计时，包含组帧、预取等待和提交。每完整提交该预测的一步才增加一个周期。历史填充和跳拍不增加额度。预测窗口仍从原请求拍起算。预取时间过长会消耗首步额度。
2. **再看本拍是否来得及。** [Robot](../dexmani_real/devices/robot.py) 取本次提交、旧目标和手反馈中最早的期限。策略还受本拍末尾和试次截止约束。发布臂目标前预留 `hand.submission_budget_s`，默认 15 ms。以 16 Hz 为例，整拍 62.5 ms，读取、推理、解码和发布合计必须少于 47.5 ms，其他期限还可能缩短窗口。预算参考 [XHAND 1 通信说明](https://docs.cloud.robotera.com/manuals/XHAND-1/v4.0/) 中约 12 ms 的总线交换时间，需按实机端到端延迟校准。控制进程须在截止前确认手部写入。即使 SDK 已及时返回，进程收到确认时到达或越过截止也按提交故障记录。
3. **核对目标。** 关节输出只修正端点附近两个 float32 间距内的舍入误差，真实越界会拒绝。末端请求仅在工作区容差带内投回边界。首步和保持后以新鲜实测为起点，连续动作以上一次完整提交为起点。允许变化量为各自的目标变化率乘以至多一个周期的实际间隔。默认臂为 π rad/s，手为 4 rad/s。上一拍推理较慢时，可在本拍内等到允许提交的时刻。超过整拍额度会拒绝，保留原始请求。目标变化率不能用于推断实际运动速度。

末端策略在设备检查前还要经过 [Pink 末端跟随](../README.md#xarm7-末端跟随)。默认每轴同时受 75°/s 和 5°/拍限制，相邻两拍的单轴目标速度最多相差 100°/s。连续切换预测窗口时保留已提交目标的历史，制动保持或人工接管后重新锚定。急反向和远目标可能只执行一部分。

目标与本拍关节反馈的偏差上限暂设 25°。无法继续接近时以 `action_rejected: ik_no_progress` 结束本轮，反馈限幅后无法前进时为 `action_rejected: ik_tracking_limit`。若上次提交的参考已经超限，直接结束本轮并报告关节和偏差。

比较策略时请固定 IK 参数和控制周期。离线重算末端动作时，另一种 IK 即使到达相同末端位姿，也可能选取不同的七轴构型。测试反馈约束时应使用该求解器自身命令对应的真实或模拟反馈。仅跳拍而未制动时，保留原来的臂形锚点和最近一次完整提交的目标。Raw 的 `segment_starts` 不能单独确定重新锚定时刻。

拍内等待会持续处理按键、设备反馈和取消。时间不足时跳过本拍，禁止追发。错过交接、预测超龄、长时间跳拍、跟踪过期或手部反馈待恢复时，控制器尝试保持并用新观测重新预测。

从试次启动到首次提交也检查手部反馈中断。即使两次轮询之间 CRC 已恢复，故障前的首条预测、已缓存的动作和旧观测都会作废。保持期间再次中断时，须重新确认保持，并丢弃仍在计算的旧请求结果。

同步末步的设备租期为补段超时后留出一拍制动时间，仍受设备租期上限约束。臂进程取走制动后才允许续租或恢复。制动或旧目标到期、关节反馈过期、场景点云无效或联合提交发生故障时，结束本轮。

## 评测口径

使用上面的 `--output` 后，每次运行生成 `rollouts/pick_apple/session_*`。在 `run_config.yaml` 中对照 `declared_execution` 和 `effective_parameters.execution` 确认实际执行参数。检查训练与现场预处理差异时，对照 `training_processing` 和 `effective_parameters.actual_processing`。

比较调度模式时固定任务、权重、推理步数和控制周期。`--seed` 默认 0，每轮重置一次，暂停和交还沿用轮内随机序列。

`session_result.json` 的 `episodes` 保存每次尝试。**`started_utc` 非空的试次计入轮数，包括提前结束和丢弃录制的试次。** `duration_complete` 只表示达到时限。成功与否按任务标准单独标注，自主和人工辅助试次分开统计。

`counts` 汇总尝试次数、实际启动次数、有人工提交的轮次、有提交故障的轮次和各结束原因的次数。普通轮先停止动作，再处理录制与在途推理。会话退出时先关闭设备，再完成末轮收尾。文件发布后发生的故障仍可将本轮升级为 `failed`，导出时会[关联对应轮次](data.md#选择动作监督)。

| 每轮指标 | 含义 |
| --- | --- |
| `duration_s` | 从进入控制到控制循环首次判定本轮结束，含轮内等待、暂停和人工接管，排除启动预热和停机收尾 |
| `policy_submissions` / `policy_submission_hz` | 策略[完整提交](data.md#raw-录制)次数及除以非零 `duration_s` 得到的整轮平均提交频率 |
| `inference_ms` | 模型线程开始组帧到预测成功返回，含后来丢弃的预测，排除预热。`count` 为返回次数 |
| `first_action_ms` | 按请求只统计首次完整提交，从最新输入行最早的必需来源算到手部 SDK 回执 |
| `submission_interval_ms` | 相邻两次策略完整提交的手部 SDK 回执间隔，包含中途暂停和接管 |
| `publication_to_confirmation_ms` | 完整提交中，从臂目标发布到控制进程收到手部确认的耗时，含人工提交。核定预留时间时也要检查未确认和超时记录 |
| `prediction_wait_slots` / `insufficient_budget_slots` / `prediction_expirations` | 等待预测的拍数、动作已选但不可按时提交的拍数、因预测已过期或首步时间不足进入保持的次数 |
| `skipped_slots` / `handoff_misses` | 跳过的控制拍数 / 错过交接而进入保持的次数 |
| `submission_failures` | 提交故障及已发生的设备操作。例如臂目标已经发布，手部确认超时。这类请求不计入完整提交，也不生成动作标签 |

延迟按每轮报告 `p50` 和 `p95`。判断机器人何时到位，还需查看[实测轨迹](data.md#检查与真机回放)。

### 追溯某一步

启用输出后，每轮结束时将完整提交写入 `episode_001_trace.json` 等文件。按 **D** 丢弃或没有完整提交时，`trace_path` 为 `null`。时间使用主机单调时钟纳秒，拍号和动作下标从 0 开始。

- 在 `steps` 按执行拍 `slot` 查找动作。`arm_published_ns`、`arm_taken_ns`、`hand_sdk_reply_ns`、`hand_confirmed_ns` 分别记录臂目标发布、臂进程取走、手部 SDK 回执和控制进程确认。等待和制动不占用动作条目。
- 策略动作的 `action_index` 是预测窗口内的下标。用 `request_slot` 查 `requests` 中对应的历史来源时间、序号和首帧补齐数 `pad_left`。`handoff_slot` 是最早可切换的拍号，`delay_steps` 是 RTC 请求时预计还要提交的旧动作步数。人工动作的 `request_slot` 和 `action_index` 均为 `null`。
- 在同轮 Raw 的 `timing/rows` 中精确匹配 `control_ns`。`steps` 对应执行拍，`requests[].history` 对应输入拍。段首等待、未录制的自主动作等可能没有匹配行。日志不保存图像或点云。

提交故障单独记录在 `session_result.json` 对应轮次的 `submission_failures` 中。`rejected_before_any_submission` 表示两端都没提交，`partial_submission` 表示臂目标已发布而手尚未写入，`submission_unknown` 表示至少一端的结果无法确认。`rejected_after_submission` 表示设备侧已有操作记录，但确认迟到或最终运行检查未通过。均不补发。
