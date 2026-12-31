# 05　策略部署、动作分块与人工接管

[全景图](README.md) · [数据与训练](04-data.md) · 下一篇 [协议与接口](06-protocols.md)

[准入](#检查点是部署入口) · [模态选择](#训练列怎样变成部署输入) · [预测时序](#一次预测经过哪些阶段) · [时间预算](#时间预算) · [窗口算例](#预测窗口算例) · [接管记录](#接管时控制表怎样变化)

模型一次返回一段物理动作，控制线程每拍至多提交其中一步。模型决定预测内容，调度器决定本拍选哪个下标，设备层决定能否及时下发。分析卡顿或跳步时，要同时看 `slot`、`request_slot`、`action_index` 和提交记录。

## 检查点是部署入口

[load_session_policy](../../dexmani_real/policies/inference.py) 在本机导入 `dexmani_policy.deployment.load_policy`。调用方提供可信的训练目录或模型文件。配置 `execution.device`、`seed`、`action_steps` 和 `inference_steps` 传给加载器。后两项默认沿用检查点，分别控制执行前缀长度和模型采样步数。

| 边界 | 需要核对的内容 |
| --- | --- |
| 训练端 `PolicyInfo` | `task_name`、`observation_shapes`、`action_key`、`control_action_dim`、`control_dt_s`、`n_obs_steps`、`future_steps`、`n_action_steps`、`supports_rtc` 与 `data_processing` |
| [部署准入](../../dexmani_real/policies/deployment.py) | 真机格式、19 或 21 维动作及提交语义、可用模态、形状、时钟、预取上限和 RTC 能力 |
| [PolicyInputs](../../dexmani_real/policies/inputs.py) | 由现场配置重新构建对齐与预处理定义，逐项与训练元数据比较。按需检查桌面、模板、物体网格与跟踪配置 |
| [会话记录](../../dexmani_real/experiments/session.py) | `run_config.yaml` 中并列存放 `training_processing`、`effective_parameters.actual_processing`、策略信息、相机快照与采集通道 |

真机入口至少需要 `rgb`、`point_cloud`、`object_pointcloud` 之一。另可接收 `joint_state` 和 `hand_pointcloud`。当前部署不接收触觉、电流和单独的深度列。DP 常用 RGB，DP3 常用场景点云，CordViP 用手部与物体点云。场景点云按 XYZRGB 构建，若检查点只声明三列，模型只使用前三列 XYZ。具体以检查点声明为准。

### 训练列怎样变成部署输入

从 Zarr 到模型要先选列，再保留决定这些列如何生成的时钟。以 `dexmani_policy@8d52284` 的 `dexmani_policy/datasets/real.py` 和本仓 [PolicyInputs](../../dexmani_real/policies/inputs.py) 为准。

1. `read_index` 将相邻 `episode_ends` 之差与各轮 `raw_range` 的长度核对，排除重复身份和留出集混入。`export_alignment` 从导出的图像处理定义提取 `image_max_age_s`。
2. `selected_processing` 只保留模型需要的特征、所选动作以及完整的 `alignment`。`check_alignment` 验证关节、相机时钟及图像来源是否能在部署时重建。检查点将这些定义随模型交给 Real。
3. [ObservationSpec](../../dexmani_real/observations/spec.py) 按检查点恢复参与对齐的关节和时钟。只影响参考时间的流可仅读时间列。由训练对齐定义继承的关节插值仍会执行。`stack_history` 只向模型交付所选字段。

| 场景 | 结果与依据 |
| --- | --- |
| 同一份 `rgb` 预设切换 `action` 与 `action_ee` | 可复用其观测和来源索引。两个标签列分别核对 19 与 21 维、几何表示及回执语义 |
| 从 `joint_state + rgb` 中只取 RGB 训练 | 训练没有关节输入张量，原有的关节参考时钟仍可能改变取图结果 |
| 自定义导出同时有 `rgb + point_cloud`，训练只选 RGB | 原数据按彩深组成的 `timestamp_ns` 选样。普通 RGB 训练要求 `rgb_timestamp_ns`，会被拒绝。应从 Raw 按 RGB 时钟导出 |
| 物体跟踪与 RGB 一起导出，训练时去掉物体列只留 RGB | 原图像按 `tracked_source` 取样。普通 RGB 路径无法复现跟踪源帧选择 |
| 同名点云、形状相同，替换了模板或修改了滤波参数 | 还要比较模板摘要、点序、网格与处理配置。形状检查通过后仍可能报 `训练与实际预处理不一致` |

四种内置预设、监督范围和动作列见[导出说明](04-data.md#如何生成-zarr)，全部字段的单位与可部署性见[观测字段速查](03-perception.md#观测字段速查)。

### 离线预检的覆盖范围

```bash
python scripts/run_policy.py "$POLICY" --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

两条路径都在创建键盘监听与设备进程前返回。按输入形状构造零值和固定种子的随机点云，普通模式预热预测，RTC 还预热条件预测。`action_ee` 对整个返回窗口解码 6D 旋转。DAgger 还需准备 VR 标定与重定向对象。预检不测真实帧时效、每拍 IK 可行性、硬件延迟或任务成功率。参数详见[部署与接管](../../scripts/README.md#部署与接管)。

## 一次预测经过哪些阶段

```mermaid
sequenceDiagram
    participant C as 控制线程
    participant O as 观测与几何
    participant S as 动作调度器
    participant M as 模型线程
    participant R as 臂手控制层
    C->>O: 冻结序号与取样
    O-->>C: 对齐值与有效期
    C->>S: 加入历史，处理已有结果
    opt 满足预测条件
        S-->>C: PredictionRequest
        C->>M: 历史快照及可选 RTC 前缀
    end
    opt 预测已返回，可跨拍
        M-->>C: 预测窗口
        C->>S: 仅接纳匹配的结果
    end
    alt 本拍有可执行动作
        S-->>C: 所选下标、动作、截止时间
        C->>C: 解码、求解与复核
        C->>R: 提交关节目标
        R-->>C: 本次提交状态
        opt 完整提交
            C->>S: commit 推进游标
        end
    else 等待或过期
        C->>C: 跳拍或终止
    end
```

[策略控制拍](../../dexmani_real/experiments/rollout/policy.py) 在拍首及需要时收集结果。`async` 和 `rtc` 可以在执行旧窗口的同时发起新预测，控制线程不等待本次新请求。`sync` 等待期间继续服务键盘和反馈，并为手部写入留时间。重计算后只复核已选请求，不在提交前临时切换窗口。

**输入。** `stack_history` 按从旧到新堆叠 $T$ 帧，历史不足时复制本段首帧。RGB 按彩色帧号复用校正结果，场景点云按 `(generation, image_sequence)` 复用计算任务。几何线程有未完成的旧任务时不能叠加新任务。取帧和 FK 的顺序见[在线与离线的公共路径](03-perception.md#在线与离线的公共路径)。

**模型接口。** `dexmani_policy/deployment.py` 的 `PolicyRuntime.predict` 接收无 batch 维的历史字典。策略端转换张量、处理图像与点云通道、执行模型和动作解码。返回有限的 `float32[F,D]` 物理值，$F$ 为 `future_steps`，$D$ 为 19 或 21。Real 复制返回数组，以免下次推理覆盖旧动作。在线会话首次准备模型时预热一次，每轮准备时都调用 `reset_episode`。

**机器人的动作解码。** [decode_action](../../dexmani_real/policies/outputs.py) 将当前步转为双精度。`action` 直接拆臂手角。`action_ee` 将前 3 维解释为基座系绝对位置，后接 6 维旋转，末尾 12 维为绝对手角。超出工作区加容差的请求被拒绝，容差内位置裁到名义工作区再求 [IK](02-control.md#机械臂微分-ik)。

对旋转的两个列向量 $a,b$，[Gram–Schmidt 解码](../../dexmani_real/geometry/pose.py) 先检查长度和近共线退化，再构造

$$
x=a/\lVert a\rVert,\qquad
y=\frac{b-(x^\top b)x}{\lVert b-(x^\top b)x\rVert},\qquad
R=[x,\ y,\ x\times y].
$$

对模型直接输出的关节仅修正限位与步长附近的浮点舍入误差。明显越界留给控制层拒绝。首步相对提交前实测复核，连续步相对上一个完整联合目标检查。未完成提交时不会把候选臂目标写入 IK 参考。

## 三种调度方式

[ActionChunkScheduler](../../dexmani_real/policies/action_chunking.py) 最多接纳一个在途请求。`pending` 是请求身份，`ready` 是其返回值，`current` 是正在执行的请求。`cursor` 是下一可用游标，`stop` 是本次执行区间的排他上界。它们由控制线程维护。

| 模式 | 新窗口如何发起 | 首个可执行下标 | 窗口交接 |
| --- | --- | --- | --- |
| `sync`，默认 | 当前执行前缀消耗完再请求 | 0，可在请求拍内使用 | 当拍有预算才等待，最后一步给下一段推理留目标有效时间 |
| `async` | 剩余步数进入预取范围即请求 | 当前拍号减请求拍号 | 跳过推理期间错过的动作，有旧窗口时错过约定交接拍会终止 |
| `rtc` | 预取并传入旧窗口剩余物理动作 | 冷启动 0，后续为 `cursor - prefix_start` | 按已完整提交的前缀长度衔接，旧窗口仍有可执行步时继续使用 |

RTC 的 `rtc_prefix` 从旧窗口当前下标一直复制到预测末尾，包含执行上界 `stop` 之后的尾部。`delay_steps` 是计划交接拍减请求拍，`rtc_guidance_cap` 默认 10.0。条件生成由策略端完成，Real 只负责传入条件和选择可执行步。模型必须声明 `supports_rtc`。

### 时间预算

设请求拍号为 $r$，周期为 $P$，预测长度为 $F$，历史中本次最新观测的最早依赖时间为 $t_s$。两个截止时间分别是

$$
t_{\rm first}=t_s+A,\qquad
t_{\rm window}=t_0+(r+F)P .
$$

$A$ 为 `execution.max_prediction_age_s`，默认 250 ms。第一次提交受观测年龄约束，之后每次 `commit` 将单步期限增加一个周期，整窗上限保持不变。当前拍还受下一拍起点、轮次时限、上一臂目标到期时间和设备反馈期限约束。

- 异步和 RTC 默认预取 1 步，需 $F\geq3$。设执行步数为 $K$，预取上限为 $\min(K,F-2)$。
- 调度器核算最早交接时间加手部提交预算。手进程还要考虑正在读反馈和上次写入后的最小间隔。预算不足可能跳过本拍，若旧目标不能覆盖下一次提交则停止。
- `prediction_expired` 指预测或目标时效不足，`handoff_missed` 指错过窗口交接。`prediction_timeout` 从单次推理开始计时，`policy_no_progress` 从策略开始等待提交起计时，默认阈值均为 1 s。交还策略时，后一个计时器从首次观察到停稳的控制拍启动。再次运动会作废已积累的预测，不会重启这个计时器。

**提交期限与臂目标有效期。** 设当前拍为 $j$，下一拍起点为 $t_{j+1}$。模型请求已经返回时，仍须在首步期限和 $t_{\rm window}-dP$ 两者中较早者之前完成窗口交接。同步模式 $d=0$，异步和 RTC 模式 $d=1$。激活时最多执行 $\min(K,r+F-j-d)$ 步。臂目标的有效期另算。

| 本次选择 | 调度器计算的 `arm_expires_ns` 所对应的时刻 |
| --- | --- |
| 同步执行前缀的最后一步 | $t_{j+1}+\min(A,FP)+P$，给下一次推理留时间 |
| 其余情况 | $\min(t_{\rm window},t_{j+1}+A)$ |

[提交前](../../dexmani_real/experiments/rollout/policy.py)还会把臂目标有效期限制在当时起 2 s 内。这个期限决定旧目标能维持多久，不能用来延长本拍的 `submit_by_ns`。

**如何判断还能否发起异步预测。** 设当前时刻为 $t$，预计交接拍为 $h$，手部预算为 $B$。[prefetch](../../dexmani_real/policies/action_chunking.py) 要求 $\max(t,t_0+hP)+B<t_{\rm first}$。以 16 Hz、冷启动下一拍交接为例，首次选动作时刻距拍首 2 ms。若 `source_ns` 比拍首早 170 ms，首次提交截止在拍首后 80 ms，预计最早完成在 77.5 ms，只剩 2.5 ms 余量。若源时间再早 2.5 ms，达到等号，冷启动时抛出 `prediction_expired`。已有可用窗口时，这次预取返回空，仍要检查旧窗口和设备期限。这段算例单独检验调度器，真实观测还需先通过各模态的时效检查。

## 预测窗口算例

用真实调度器和模拟时钟核过以下索引。设 $P=62.5$ ms、$F=8$、$K=3$，异步预取 1 步。每拍开始后 2 ms 首次尝试选动作，源时间比此时早 20 ms。同步预测在 5 ms 后返回并在当拍再次选动作，异步两种模式在下一拍选动作前拿到结果。假设每个选中的动作均完整提交，未模拟 SDK 或模型耗时分布。

表中 `A[i]` 表示第 0 拍请求的第 $i$ 步，`B[i]` 表示第 3 拍请求的第 $i$ 步，`C` 在第 6 拍请求。下标从 0 开始。

| 模式＼控制拍 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sync` | A[0] | A[1] | A[2] | B[0] | B[1] | B[2] | C[0] | C[1] |
| `async` | 等待 | A[1] | A[2] | A[3] | B[1] | B[2] | B[3] | C[1] |
| `rtc` | 等待 | A[0] | A[1] | A[2] | B[1] | B[2] | B[3] | C[1] |

区别在冷启动最明显。`async` 的第 0 步已经错过。RTC 首次没有旧窗口需要衔接，仍取 A[0]。第 3 拍 RTC 把 A[2] 至 A[7] 交给条件预测，并在本拍提交 A[2]。第 4 拍游标为 3，前缀起点为 2，故从 B[1] 开始。若某步没有完整提交，不能照抄本表推算 RTC 下标。

**如果 B 晚一拍才返回。** 沿用同一组参数，假设 B 在第 5 拍选动作前才就绪，控制线程仍按时处理每一拍。`async` 在第 4 拍就因 A 的时间下标达到执行上界而触发 `handoff_missed`。RTC 在第 4 拍仍有在途请求，旧目标和窗口期限也足够，允许等待。该拍没有提交，第 5 拍依旧选 B[1]。这个差异可以用 `request_slot`、`action_index` 和 `skip_reason` 交叉核对。

**如果控制线程漏掉一拍。** 这与上面的晚返回有不同后果。`open_tick` 检测到跳拍就清空调度历史与窗口，旧请求失效。若仍在 `POLICY` 阶段且已有提交，漏拍总时长达到 $A$ 时本轮终止。即使时间更短、控制得以继续，Raw 的 `slot` 断点也会影响[训练验收](04-data.md#回放与导出的分流)。

## 控制权切换

```mermaid
flowchart LR
    P["POLICY<br/>策略执行"] -->|V 请求接管| H["HOLD<br/>制动与保持"]
    H -->|策略首步提交| P
    H -->|专家首步提交| E["EXPERT<br/>人工跟随"]
    E -->|V 交还或空格暂停| H
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef device fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class E data
    class P control
    class H device
```

[Trial](../../dexmani_real/experiments/rollout/episode.py) 分开保存 `phase`（当前阶段）与 `desired`（期望控制者）。图中显示 DAgger 的常用路径，从 `POLICY` 开始，三个阶段都可以结束本轮。V 按当前意图切换。期望控制者为专家时，V 请求交还策略，空格暂停手动跟随。暂停后按 V 请求专家恢复。纯示教初始为 `EXPERT`，V 只用于从暂停恢复。自主策略没有 VR 接管入口。

1. `begin_hold` 清空 IK 和遥操作参考，使观测历史与动作窗口失效，增加 `generation` 并标记切段。发送臂减速保持与独立手部保持，按需更新臂保持有效期。暂停时 `desired=None`。
2. [VRRecovery](../../dexmani_real/teleop/tracking.py) 从保持后重新累计臂手停稳证据。两者需至少 0.30 s，手还需至少 3 个有效样本。人工接管另需腕部与手形稳定，默认跨至少 3 个新配对间隔、两路均持续至少 0.10 s。首拍用同一实测快照建立腕部和抓握参考。
3. 切换不会强行中断已开始的模型计算。旧结果仍回收，但请求身份与当前 `pending` 不符时丢弃。若上一段有历史，下一段首次预测前在模型线程 `reset_state`，避免旧推理写回递推状态。HOI 需等待源帧达到新段 `camera_floor`。
4. 交还策略时要求停稳和新观测，重新填充历史。若等待期间再次运动，清空已积累的历史与预测。只有新控制者首个目标完整提交后，`activate` 才切换阶段并记录事件。

运行时允许多次纠正。要用于当前 `human` 导出，每轮只能有一个连续人工段，且整轮必须通过[控制连续性验收](04-data.md#回放与导出的分流)。

## 接管时控制表怎样变化

以下使用[同一轮合成 DAgger 记录](04-data.md#同一轮为什么有三个回放段和一个训练段)。`desired` 是运行时意图，Raw 直接保存的是 `phase`、`generation` 和事件。表中假设两次 V 均发生在两拍之间。

| Raw 行或拍间 | 操作或等待 | `desired` | 控制表可见的阶段与代次 |
| --- | --- | --- | --- |
| 34 | 策略提交本拍动作 | `POLICY` | `POLICY / 0` |
| 34 与 35 之间 | V 请求接管，清除旧预测 | `EXPERT` | `vr_operator_v` 事件关联行 34，原动作仍归策略 |
| 35 至 40 | 等臂手及 VR 稳定 | `EXPERT` | `HOLD / 1`，`vr_wait` |
| 41 | 建锚并完成首个专家目标提交 | `EXPERT` | `EXPERT / 2`，记录 `EXPERT` 事件 |
| 64 与 65 之间 | 再按 V，开始交还 | `POLICY` | 第二个 `vr_operator_v` 关联行 64 |
| 65 至 70 | 等停稳和新策略观测 | `POLICY` | `HOLD / 3`，`return_pending` |
| 71 | 新预测首步完整提交 | `POLICY` | `POLICY / 4`，记录 `POLICY` 事件 |

读表时特别注意三个更新点。

- `begin_hold` 和 `activate` 各将 `generation` 增加 1。`open_tick` 在拍首写入当时的阶段。`activate` 随后会把本拍改写为新控制者及新代次，因此第 41 行已经是可训练的专家动作。用按键行或第一条 `HOLD` 行切分都会提前。
- [录制器](../../dexmani_real/datasets/raw/recorder.py)的 `tick_index` 等于已登记的拍数减 1。拍间事件归到最近登记的行，首拍前可为 −1。按事件的 `timestamp_ns` 恢复先后，按 `ticks.phase` 和 `commands.source` 判断动作归属。相同的 V 事件名本身不能区分接管与交还。
- 进入保持时标记新段。下一拍有前一行时，`camera_floor` 取当前冻结相机序号与前一行冻结序号加 1 的较大者。若上一行和当前行都冻结在 135，跟踪结果至少要引用 136。`hoi_before_segment` 表示跟踪源帧尚未越过这条边界。此下界只约束 HOI，普通 RGB 与场景点云仍按各自的[对齐规则](03-perception.md#在线与离线的公共路径)选帧。
