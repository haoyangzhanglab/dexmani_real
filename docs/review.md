# DexMani Real 持续代码评审

> 2026-12-23 · 基于 Real `aa7fb21` 的工作区 · **19 项开放，5 项 P1、9 项 P2、5 项 P3**。本次复核源码并调整优先级，沿用已有离线证据。版本与验证范围见[复核记录](#history)，使用方法见 [README](../README.md)。

[问题索引](#rules) · [P1 动作与数据完整性](#critical) · [P2 控制与录制](#traceability) · [P2 恢复与标定](#vr) · [P3 数据与算法](#features) · [实施与验收](#order) · [当前架构](#current) · [精简清单](#simplify) · [四库复用](#references) · [算法对照](#algorithms) · [已实施与验证](#implemented)

<a id="summary"></a>
## 1. 评审结论

**先核查机械臂能否跟上连续目标，以及进入保持后谁能恢复控制。** [R2](#r2) 先记录跟踪偏差，[R18](#r18) 先区分坏帧和求解拒绝。套用 IK 阈值或改变重新按 V 的条件都会改变动作行为，须单独验收。采集侧可以并行复现 [R9](#r9) 的迟到按键和 [R1](#r1) 的末拍告警。使用手部点云的实验还要核对 [R7](#r7) 的模板身份。

<a id="gate-review"></a>
### 本次调整

- **升至 P1**　[R18](#r18) 涉及坏帧后能否沿用已有恢复请求，异常当拍没有发出新目标。[R7](#r7) 中同点数手模板可改变输入并通过现有校验。HOI 跟踪设置混用时，部署预检已有拒绝机制。原始深度单位差异影响离线比较。
- **移至 P2**　[R4](#r4) 的反例中没有执行过期预测，默认单轮有 60 秒上限。若要开启不限时异步运行，先验证两条无进展路径。[R3](#r3) 的零余量问题只在启手且周期过短时触发，运行时会拒绝提交。
- **分出 P3**　开环复现、等价配置和算法取舍各有不同的实验目标。保留现有训练标签、点云筛选和手形约束，先做对照。[已完成的职责合并](#implemented)移出待办，[整批目录迁移](#target)仅保留为备选。

**固定实验约定**　示教、策略执行和 DAgger 人工接管中，XHand 单独过流时告警并继续。通信故障、回包未知和严格恢复分别处理。保留常用脚本、CLI、配置入口与既有数据含义。运动、训练筛选和标定准入的变更单独评审。

<a id="baseline"></a>
**排序口径**　先看后果能否挽回，再看现有检查能否拦截、触发条件和证据范围。P1 优先核查运动授权、录制损失和可能被静默接纳的错误来源。P2 处理运行无进展、时序与证据缺口、标定诊断。P3 用于复现、减少误拒和需要任务对照的算法选择。顺位表示建议先核查什么，具体依赖见[实施顺序](#order)。现场发生率仍待实测。

**证据读法**　“源码”对应链接指向的实现。“复测”和“前次”沿用[原评审记录](#history)，包含模拟设备、构造输入和内存变体。“建议”待实现和验收。行、槽和关节下标从 0 开始，区间左闭右开，J1 指臂的第一个关节。

<a id="rules"></a>
### 问题索引

| 顺位 | 编号 | 优先级 | 现象与适用范围 | 首个可验证的动作 |
| ---: | --- | --- | --- | --- |
| 1 | [R2](#r2) | P1 | 模拟实测不变时，五个递增目标均通过提交前检查 | 并列记录前次目标、本次候选与新鲜实测的偏差 |
| 2 | [R18](#r18) | P1 | DAgger 把退化手形与求解拒绝合并，保持后可能沿用旧恢复请求 | 对照此前已按 V 和未按 V 两种恢复路径 |
| 3 | [R9](#r9) | P1 | S/C/Q 后、首次去留决定前到达的 D 可丢弃 Raw 或 trace | 对照按键顺序、去留决定与发布结果 |
| 4 | [R1](#r1) | P1 | 告警可能错拍或末拍漏筛，后续观测还可引用告警样本 | 分查命令、插值端点、逐指触觉和停机保持 |
| 5 | [R7](#r7) | P1 | 同点数手模板可静默替换，跟踪配置和深度单位另有边界 | 比对手模板点序、分段与内容，核对历史来源 |
| 6 | [R4](#r4) | P2 | 输入健康时，异步任务可能不返回，也可能从未发起 | 分别统计在途时长与连续无可行首步的拍数 |
| 7 | [R3](#r3) | P2 | 启手示教周期不大于手部预算，预检通过但到拍无法提交 | 测试周期与预算相等及相差 1 ns 的配置 |
| 8 | [R13](#r13) | P2 | 首步按时提交，臂首条伺服仍可晚于预测年龄 | 以同一来源时钟分列提交、伺服和实测 |
| 9 | [R14](#r14) | P2 | 超时交错可留下零回包时间和成功码，该拍仍判提交未知 | 对照首写与 CRC 重试，记录和匹配使用同一份回执 |
| 10 | [R10](#r10) | P2 | 封口后仍可能多写流样本，已有反例中训练区间未变 | 在取序号中途封口，逐流核对冻结上限 |
| 11 | [R6](#r6) | P2 | 构造的漏断段和回执逆序可通过逐行审核 | 分开核对时间连续性与真实发布前驱 |
| 12 | [R5](#r5) | P2 | 纯臂恢复窗较短，手部两次间断越界可被判持续 | 独立记录设备停稳、VR 稳定和连续越界时间 |
| 13 | [R19](#r19) | P2 | 手眼标定恰好 10 组时跳过留一诊断，单一姿态可能主导结果 | 区分未运行、求解失败和成功折的外参变化 |
| 14 | [R12](#r12) | P2 | VR 标定收包跨度足够，内点接收跨度仍可为零 | 对照总跨度、内点跨度及独立方向真值 |
| 15 | [R11](#r11) | P3 | 开环训练窗口和在线预取所用历史行可能不同 | 按请求记录历史行与补帧数，保留训练段定义 |
| 16 | [R16](#r16) | P3 | 未生效参数或同周期的频率表示会误拒，部分校验跨操作生效 | 对照等价配置、真实差异与各入口实际用途 |
| 17 | [R15](#r15) | P3 | 合成小物体平移一像素可消失，整帧点数仍可达标 | 同时评估物体覆盖和空桌误留 |
| 18 | [R8](#r8) | P3 | 零强度手指仍影响对捏竞争，食指两处限制效果不同 | 固定求解器，逐项比较权重、开度与释放 |
| 19 | [R17](#r17) | P3 | 人手稳定与相对目标稳定可给出相反判断 | 固定机器人起点，比较输入与目标的稳定窗口 |

<a id="critical"></a>
## 2. P1　动作、恢复授权与数据完整性

<a id="receipt"></a>
### 如何判断动作是否执行

审查时按 `command_id` 关联臂回执，用 `tick` 找观测。独立手部保持还需其自身的尝试标识。同一拍可能发生保持，不能把该拍最后一次写入当作监督。

| 阶段 | 谁能证明 | 可据此下的结论 |
| --- | --- | --- |
| 候选和尝试 | [Episode.submit_target](../dexmani_real/runtime/episode.py#L216-L275)、[Robot.send_action](../dexmani_real/devices/robot.py#L223-L272) | 选择了目标并开始尝试。录制回调可先于设备校验 |
| 臂发布 | [ArmChannels.publish_goal](../dexmani_real/devices/arm/protocol.py#L90-L120) | 邮箱持锁写入成功，记录 `arm_published_ns`。新的联合目标还要求上个有效目标有首次伺服成功回执 |
| 手写入与主线程确认 | [Robot._submit_command](../dexmani_real/devices/robot.py#L332-L395) | 按次记录 SDK 写入，超时可能缺回包或返回码，见 [R14](#r14)。`hand_confirmed_ns` 是主线程确认时刻。外层 `complete` 表示提交过程完成，告警模式可带过流码 |
| 臂首条伺服结果 | [XArm7.servo](../dexmani_real/devices/arm/xarm7.py#L92-L116)、[收集结果](../dexmani_real/devices/arm/protocol.py#L81-L88) | 设备进程取走目标、检查准入、SDK 返回。可早于或晚于手部确认，不代表机械臂到位 |
| 实测与停稳 | [臂](../dexmani_real/devices/arm/standstill.py#L21-L44)、[手](../dexmani_real/devices/hand/standstill.py#L25) | 只能由后续有效采样证明跟踪和稳定情况。过流恢复另有条件 |
| 数据准入 | [command_rows](../dexmani_real/storage/hdf5_writer.py#L16-L52)、[RawReader](../dexmani_real/storage/hdf5_reader.py#L257-L290) | 以实际提交目标为动作。回放先审设备证据和告警，动作监督另查重发和控制者，两者都要处理断段 |

<a id="r2"></a>
### R2　联合目标按步长合规，仍能逐拍拉开与实测的距离

**复测**　对 [Robot._check_position](../dexmani_real/devices/robot.py#L274-L330) 输入持续更新、每拍年龄 1 ms 的 HOME 反馈。控制周期 62.5 ms，依次请求 J1 相对 HOME 为 10°、20°、30°、40°、50°，其余关节不动。每次手工设定上一条完整提交及写入时间。五次均通过该入口。默认臂目标的单拍上界为 180°/s ÷ 16 = 11.25°。清空提交历史后直接请求 +50°，同一入口报 `OperationCancelled`。仅检查提交前逻辑，未调用设备。

**原因**　第一步和制动后对实测检查，连续联合目标对前次目标检查。反馈新鲜不保证位置已跟上。[关节策略](../dexmani_real/deploy/actions.py#L38-L66)和[回放](../dexmani_real/replay.py#L203-L230)直接给关节目标。[IK](../dexmani_real/control/ik.py#L258-L268) 另查前次目标与实测差，并对新目标缩步。[伺服线程](../dexmani_real/devices/arm/controller.py#L253-L298) 还检查时效、准入和轨迹，但不能据此推出臂目标到实测的距离有同一上界。

**建议**　在 `Robot` 产生副作用前统一判定臂目标相对新鲜实测的偏差，分别记录前次偏差与本次候选偏差。使用 `initial_state` 的入口保留已核对起点，连续目标则读取满足时效要求的反馈。保留 IK 提前缩步、设备最终裁决和连续限速。超出经验证的边界时阻止新联合发布，沿现有中断处置，避免重置参考后继续追赶。先用完整日志分出延迟、正常加减速和异常滞后，再标定。当前 [IK 的 25°、75°/s](../dexmani_real/configs/control.py#L12-L25) 与[关节模式 180°/s](../dexmani_real/configs/xarm7.py#L28-L34) 用途不同，不直接共用数值。手部接触下的指令实测差另行研究，保留过流实验规则。

<a id="r18"></a>
### R18　坏手形帧触发的保持与恢复授权要分开审

[接收端](../dexmani_real/devices/vr/preprocessor.py#L96-L109)可发布数值有限、骨段退化的关键点。[跟踪器](../dexmani_real/teleop/follow.py#L122-L143)返回 `invalid`，没有进入求解。[示教](../dexmani_real/teleop/episode.py#L139-L145)按剩余租期处理。[专家跟随](../dexmani_real/deploy/rollout.py#L497-L507)把它和求解失败都改成 `reanchor`。[实验循环](../dexmani_real/deploy/rollout.py#L509-L537)复核控制权后，由 [`_expert_pause`](../dexmani_real/deploy/rollout.py#L489-L495) 请求保持并转入 `TAKEOVER_PENDING`。Raw 里的 `vr_reanchor` 无法区分这两种原因。

**复测**　已有配对、专家正在跟随或示教正在运行。16 Hz，手部预算 15 ms，腕姿和手形取同一归档首帧，反馈有效。分别执行 `run_control_tick` 与 `_expert_tick`，模拟时钟、设备、通道读数和保持回执。下表只列异常拍，两条路径都没有提交新的位置目标。

| 注入一拍异常 | 旧目标还剩 186.5 ms，示教 | 同样余量，DAgger | 将剩余时间单独设为 77.5 ms，DAgger |
| --- | --- | --- | --- |
| 完全重复上一对数据 | 跳过 | 跳过 | 保持，等待 V |
| 关键点比手腕早 51 ms | 断段并等待 | 断段并等待 | 保持，等待 V |
| 令点 8 与点 7 重合 | `vr_invalid`，断段并等待 | `vr_reanchor`，进入保持和自动重锚等待 | 仍等待自动重锚 |
| 手腕平移 150 mm | 保持，等待 V | 保持，等待 V | 保持，等待 V |

这里的 77.5 ms 恰好等于一拍加手部预算，[`can_wait`](../dexmani_real/teleop/teleoperator.py#L64-L77)已不允许继续等待。专家分支遇到退化手形会更早请求保持。该模拟已设定一次有效的恢复请求，[重置时保留请求](../dexmani_real/teleop/recovery.py#L97-L111)，所以接下来进入无需再次按 V 的等待路径。示教在同样的 77.5 ms 余量下也会请求保持。是否保留旧零点和是否允许自动恢复，应分别核对。

**时间边界**　用桩函数代替 `send_hold` 和 `refresh_hold`，模拟保持当场确认，其后 VR、臂、手均静止，臂 25 Hz、手 30 Hz，拍间每 5 ms 观察。第一个新配对只建立基准，直到第六个后续控制拍（375 ms）[`VRRecovery.ready`](../dexmani_real/teleop/recovery.py#L139-L157)才首次为真。仅在控制拍观察的另一组为 437.5 ms。两者都未包含实际制动、求解复核或硬件提交耗时，不能当作现场恢复时长。

**建议分两步**　先在 `_expert_target` 合并两种结果前区分 `invalid` 和求解拒绝，用现有事件记录原因，保持 `_expert_pause` 的阶段决策不变。再用静止抓握、主动移动、单帧及连续坏帧对照。仅在旧参考、连接、腕姿连续性和预算都仍有效时，才评估短缺口跳过且不续租。退出缺口仍须完整新配对，不插值坏手形，不把重发记成监督。预算不足时先保持，独立决定恢复授权。保留断连、跳变、主动离合、手反馈中断和部分提交的原处置。

[LeFranX 的处理失败分支][lf-processing-loss]有缓存时将其送入动作转换，否则返回十二个零。单独模拟该分支的检测失败，两个结果均可复现，关节顺序和零值风险见[手部对照](#hand)。[EgoSteer 切换人工控制时抓取双腕参考][ego-capture-arm]可借鉴其参考建立时点。两者都不能代替本地对剩余期限和恢复授权的判断。

<a id="r9"></a>
### R9　结束原因和录制去留在不同时刻决定

[示教操作表](hand_retargeting.md#录制一轮)和[策略说明](policy_deployment.md#连接真机)均约定 S/C 保存、Q 保存退出、D 丢弃。[键盘回调](../dexmani_real/ui/keyboard.py#L64-L85)收到 D 就在 [request_discard](../dexmani_real/runtime/session.py#L193-L206) 中锁定丢弃。S/C 只请求停止，Q 只请求退出。主线程按 [terminal_action](../dexmani_real/runtime/session.py#L24-L38) 选择结束原因，直到 [finish_recording](../dexmani_real/runtime/episode.py#L286-L309) 才默认保存。[封口](../dexmani_real/runtime/record.py#L160-L169) 只冻结各路末序号。因此指令是否生效取决于停机、模型回收和主线程调度。

**复测**　在两种 Episode 上用实际 `Keyboard.handle_key`、`terminal_action`、`finish_recording(closing=True)`，模拟输入按下与释放，无监听器、无设备、无录制器。先按 S、C 或 Q，第一次收尾决定前再按 D，`save_recording` 均为 `False`。先完成保存决定再按 D，决定不变。Q/D 同批的两种顺序均为 `quit` 且丢弃。可见保存键尚未锁定去留，D 能先锁定丢弃。

**前次文件对照**　两拍已确认目标，用真实录制线程写临时目录，模拟设备停稳。

| 时序 | 结束原因 | 最终文件 |
| --- | --- | --- |
| 单按 S 或 Q | `operator` 或 `quit` | `published`，可读两拍 |
| 已处理 S，模拟设备停止期间收到 D | `operator` | `not_published`，目录为空 |
| 已处理 C，`seal` 后、首次收尾决定前收到 D | `operator` | `not_published` |
| 已处理 Q，停止期间收到 D，或 Q 与 D 在同一批 | `quit` | `not_published` |
| 先 D，后 Q | 同批为 `quit`，分批可保留 `operator` | `not_published`，符合先丢弃的意图 |
| S 的收尾已完成，再按 D | `operator` | 已发布文件不受影响 |

前次只开 trace 时，用一次请求和一组 8×19 合成预测重复多种时序。[策略报告](../dexmani_real/deploy/rollout.py#L680-L691)同样受该决定影响。单按 Q 有可读的 `episode_001_trace.json`，Q 后停机期间收到 D 则 `discard_requested=true`、`trace_path=null`。两者的结束原因都是 `quit`。

**建议**　[DexRoam][dr-decision] 限定了可接受去留决定的状态，[EgoSteer][ego-pedal] 明确另设停止后可丢弃的操作，[LeFranX][lf-save] 在清空重录和保存之间只走一个分支。本仓没有定义组合按键的先后规则。建议以本轮首次明确的保存或丢弃为准。可复用 `Episode.decide_recording` 的首次决定逻辑。S/C/Q/D 共用一个短回调，在现有 `motion.lock` 内登记，停止、退出和急停仍立即生效并允许升级。保留结束原因优先级，自动结束或故障没有明确选择时沿用原收尾规则。无需新增确认步骤和状态机。

验收应覆盖同批两种顺序、迟到按键、准备中取消、无 Raw 但有 trace、写盘失败和下一轮启动。核对 `discard_requested`、故障报告、Raw 与 trace 的实际去留。请求保存和发布成功应分别报告。该反例只证明组合按键窗口，未发现单按保存键自行丢弃。

<a id="r1"></a>
### R1　XHand 告警的发生时间、动作归属和恢复结果需要分别记录

**不改变实验要求**　[会话](../dexmani_real/runtime/session.py#L91-L103) 在示教、策略、DAgger 中启用过流告警继续模式，范围还包括该会话内的待命及普通保持。[H/T 临时切换为严格处置](../dexmani_real/runtime/session.py#L208-L246)，已有锁存不会因为切换策略而消失。独立点动、设备检查和回放沿用各自严格处置。单独过流与同时存在通信故障、回包未知或反馈过期须分别记录。代码中的 [SDK 1501035 和关节板 110](../dexmani_real/devices/hand/feedback.py#L12-L14) 是不同层级的证据。

**R1a　告警在哪拍发生，哪条命令会被排除**

[SDK 已报告过流时，即使没有有效读数也会上报告警](../dexmani_real/devices/hand/xhand.py#L301-L317)。[驱动](../dexmani_real/devices/hand/xhand.py#L414-L439) 日志能显示操作和已知关节，[独立队列](../dexmani_real/devices/hand/process.py#L29-L38) 只保存时间戳。[录制器](../dexmani_real/runtime/record.py#L133-L143) 按 `control_ns` 标注事件所在拍，[读端](../dexmani_real/storage/hdf5_reader.py#L240-L255) 另按上一结束点至本次 `max(cutoff_ns, hand_confirmed_ns)` 筛选，不含臂首次伺服返回。读端还合并最新手反馈的告警及关节掩码、命令标记和 SDK 码。下表只改变独立告警的时刻。

**复测**　16 Hz，构造正常结束的示教。以第 0 拍为起点，`cutoff_ns` 在 +1 μs，臂发布 +3 ms，手部 SDK 写入起止 +4/+8 ms，父进程确认 +9 ms，臂首条伺服 +11 至 +22 ms。两路反馈为 HOME，手回包为 0。将独立事件写入临时 Raw，逐项核对读端、Zarr 导出与回放候选段，未发动作。

| 总拍数 | 告警时刻 | Raw 事件所记拍号 | 导出和回放保留的行 |
| ---: | --- | --- | --- |
| 2 | 无 | 无 | `[0,2)` |
| 2 | 7 或 9 ms | 0 | `[1,2)` |
| 2 | 10、21 或 22 ms | 0 | `[0,1)` |
| 1 | 21 ms | 0 | `[0,1)`，最后一拍仍入选 |

**建议**　有直接命令号、读写来源或保持尝试号的告警优先按来源查。对无法直接关联的独立事件，另算一版保守窗口，结束点取 `max(cutoff_ns, hand_confirmed_ns, servo_returned_ns)`，前开后闭，首拍包含 `control_ns`。遇到空拍、保持、区间重叠或缺回执，保留事件并标明归属不确定。窗口只能筛出时间上相关的命令。旧数据保留原口径，变更筛选时逐行报告差异。

**R1b　无 Raw 时也要能核对发生过什么**

[普通策略默认不录 Raw 和 trace](../dexmani_real/deploy/evaluate.py#L42-L72)，[RolloutResult](../dexmani_real/deploy/results.py#L38-L68) 也没有结构化过流统计。建议事件带序号、主机时间、读写或保持类型、已知错误码和关节掩码。每轮汇总次数、首末时间、受影响命令数与归属不明数。日志限频不影响计数，缺少采集与零次告警分开表示。

**R1c　保持收到回包和恢复成功要分开判断**

前次用模拟回包和静止反馈检查了两条路径。

- 用模拟 SDK 回包调用 [XHandProcess._exchange](../dexmani_real/devices/hand/process.py#L293-L359)。告警模式下普通 `hold`、`stream_hold` 收到 1501035 都记 `complete` 和确认时间，后续[普通停机保持](../dexmani_real/devices/hand/process.py#L183-L197) 可复用这个时间。严格模式同码抛 `HandOvercurrent`。这证明收到过回包，无告警恢复和物理停稳仍需独立证据。
- 向 [HandController](../dexmani_real/devices/hand/controller.py#L40-L114) 注入 40 ms 间隔的静止样本，第 5 帧插入告警，稳定窗口重新累计。第 13 帧尝试恢复仍拒绝，第 15 帧无告警写回 0 可解锁，回 1501035 仍锁存。保留[停稳窗口](../dexmani_real/devices/hand/standstill.py#L25-L50)和第一次 B 恢复、下次 B 开始的授权顺序。普通告警不自动触发这套严格恢复。

**建议**　保持结果同时保存 `code` 和 `confirmed_ns`。复用保持回执时保留原始状态，区分有告警回包、无告警回包和结果未知。严格恢复仍需停稳证据与人工授权。

**R1d　停机后的状态也要进摘要**

前次在两拍均确认后，模拟停机保持因没有新反馈而在写入前被拒。执行 [Robot.stop(mode="standby")](../dexmani_real/devices/robot.py#L443-L490)，臂停稳模拟成功。[手部失败锁存](../dexmani_real/devices/hand/process.py#L378-L391) 生效，当前由 `MotionAuthority.hand_safety.fault` 报告保持失败。按操作员正常结束封口，Raw 中有 `hand_hold / hand_feedback` 且确认时间为 0，[来源摘要](../dexmani_real/storage/hdf5_reader.py#L125-L148) 和 [interruption_reason](../dexmani_real/storage/schema.py#L112-L123) 不报告该保持失败，导出和回放均可选择前两拍。原因是[结束时的保持](../dexmani_real/runtime/episode.py#L58-L66) 单独记录，未经过位置提交的失败回调。建议封口时单列末次保持结果、是否需恢复、原因及时间。写入前被拒和已写入但结果未知应有不同标记。保留前面已确认动作的独立审核，避免笼统丢弃整轮，也不能由正常结束推断设备准备就绪。

<a id="r1e"></a>

**R1e　动作被剔除后，观测仍可能使用当时的读数**

[`RawReader.overcurrent`](../dexmani_real/storage/hdf5_reader.py#L240-L255) 看当拍最新手反馈、命令和时间窗内的告警。[关节对齐](../dexmani_real/perception/alignment.py#L28-L41) 可以用更早的两侧样本，[导出](../dexmani_real/dataprocess/conversion.py#L49-L67) 没有将端点的告警带到特征审核。即使按 R1a 延长到首次伺服回包，仍不能覆盖所有观测来源。

用当前格式 `RawWriter → RawReader → export_zarr(joint_state, action)` 复现。两拍相隔 62.5 ms，使用 R1a 的回执时序。第 0 拍后 1 ms 查询的手反馈有告警，2 ms 发布，下一帧 34 ms 正常，臂最新查询为 29 ms。以 HOME 为基准，只将告警样本的首个手关节增加 0.033 rad。

| 第 1 拍所用来源 | 保留的 Raw 行 | 导出 `joint_state[7]` 相对 HOME |
| --- | --- | ---: |
| 按 29 ms 插值，左端为告警，右端正常 | `[1,2)` | +0.005 rad |
| 同一告警和时间，只将左端还原为 HOME | `[1,2)` | 约 0 |
| 保留左端偏移，臂参考改为 34 ms，命中正常手反馈 | `[1,2)` | 约 0 |
| 告警移到 34 ms 的最新手反馈 | `[0,1)` | 第 1 拍已剔除 |

左端权重为 `(34−29)/(34−1)=5/33`，因此增加 `0.033 × 5/33 = 0.005 rad`。另将告警放到首拍之前，较新的样本正常，[拍前历史](../dexmani_real/runtime/record.py#L92-L99)仍会参与首拍插值。

**只看插值端点也会遗漏触觉**　让第 1 拍精确命中 34 ms 的关节样本。模拟 1 ms 的手反馈告警，同时拇指合力 X 分量为 51，其他手指随后正常归零。在 34 ms 仅令拇指合力不可用，经 [`tactile_samples`](../dexmani_real/devices/hand/feedback.py#L134-L167) 解析、[`XHandState.update_feedback`](../dexmani_real/devices/hand/feedback.py#L74-L85) 更新，五指来源分别为 1、34、34、34、34 ms。加入 `finger_tactile_force` 后仍导出 `[1,2)`，拇指分量为 `51/255=0.2`。让 34 ms 五指全部正常更新，则导出 0。两次的最新关节告警位均为假，触觉均在允许的时效内。

**建议**　动作是否受告警影响由命令和事件判定。若要求训练输入也不含告警读数，在现有插值处带出实际使用的样本序号或告警位，按所选特征单列统计，区分精确命中和左右端点。触觉沿[逐指缓存的真实时间](../dexmani_real/devices/hand/feedback.py#L74-L85)另查。新增排除口径时显式版本化，不能自动把 `action` 单字段、仅回放目标和所有传感器一起排除。此反例证明来源混入，未证明读数错误或后一动作发生过流。实验仍告警继续。

<a id="r7"></a>
### R7　手模板、跟踪设置和深度单位需要三种兼容性检查

- **手模板身份缺失，已复测**　[手模板生成](../dexmani_real/dataprocess/templates.py#L17-L53) 支持同名覆盖。[加载](../dexmani_real/perception/features.py#L72-L82) 核对布局与 link，但[元数据](../dexmani_real/perception/features.py#L159-L169) 的手模板专属信息只有点数，另有公共对齐参数。对同一 HOME 姿态，将 1024 个点的局部 x 坐标统一加 0.001 m，保持名称、分段和形状不变，`hand_geometry` 的世界点平均变化 1 mm，元数据相同，`check_processing` 通过。仅操作内存副本。
- **混用跟踪设置在元数据汇总时仅告警，已复测**　固定同一份模拟模板标识，构造两条仅 `tracking_config` 不同的来源测试 [ZarrExporter._processing_metadata](../dexmani_real/dataprocess/export_zarr.py#L258-L277)。导出侧警告并置 `None`，对任一具体设置调用 [check_processing](../dexmani_real/perception/policy_layout.py#L99-L120) 均拒绝。此例验证元数据函数，未跑实际跟踪或训练。触觉校准状态有专门的逐轮检查，不应套用相同结论。
- **建议与验收**　复用 [object_layout 的几何标识方法](../dexmani_real/perception/hoi.py#L121-L134)，手模板同时包含规范化的 link 名称顺序、offsets、局部坐标与点序。相同数组重打包保持一致，改点或分段可检出。旧检查点缺少标识时标为来源待核，允许依原始模板复核，不能用当前模板自动补写历史。用于真机的训练集在导出时报告冲突来源并建议拆分。分析集可保留混合设置并明确部署限制。离线回补含未来信息，继续独立导出。

<a id="depth-units"></a>

**跨数据集比较原始深度时还要核对计数单位**

[`depth` 可离线导出，当前不直接供在线模型使用](../dexmani_real/perception/features.py#L44-L48)。[`color_counts`](../dexmani_real/geometry/camera.py#L188-L192) 保留原计数单位。[导出器](../dexmani_real/dataprocess/export_zarr.py#L214-L251)把 `depth_scale_m_per_unit` 放在 Zarr 根属性，同一训练集混用尺度会拒绝。[按字段检查](../dexmani_real/dataprocess/action_windows.py#L33-L45)只读 `data_processing`，比较两个独立数据集时看不到这个属性。

- **构造对照**　三拍、48×32、无畸变、深度和彩色坐标系重合，深度均为 0.5 m。分别按 0.001 m 和 0.00025 m 每计数写两份 Raw，导出关节、RGB、深度、内参与关节动作。前者作为模拟训练来源。用仅声明这些观测的占位策略和 `ca4d580` 的数据接口读取两个 Zarr，`data_processing` 完全一致，均得到三个开环窗口。首窗深度张量为 500 和 2,000，分别乘根属性后逐值相同。单次导出混用两种尺度的兼容检查按预期拒绝。
- **现在能做的精简**　[`resolve_deployment_config`](../dexmani_real/deploy/preflight.py#L62-L79)通过上述模拟布局，随后 [`PolicyInputs`](../dexmani_real/deploy/inputs.py#L18-L24) 明确拒绝 `depth`。复用已有 `OBSERVATION_FIELDS` 判断在线能力，由在线预检调用，保留开环分析的独立字段范围。若后续支持深度模型，只在模型输入转换处按保存的尺度转为约定单位，或训练与评测都核对相同尺度。旧 Raw 和 Zarr 继续按[原格式](data.md#字段与单位)读取，不能按 `uint16` 推定毫米。

<a id="model-input"></a>
<a id="policy-change"></a>
#### 在固定 Policy 版本验证模型输入

只使用 `ca4d580` 的提交内容。下表是指定配置的结果，两个模型都没有直接使用上面的原始 `depth`。不把相邻工作区未提交的开发内容当成基线。

| 本机相邻策略配置 | 已有导出入口 | 布局要求的最低点数 | 合成导出的每帧点数 | 两帧历史的 CPU 编码形状 |
| --- | --- | --- | --- | --- |
| `maniflow_v2.yaml`，实验名 `maniflow_v2_1` | `--preset maniflow`，等同 `dp3` | 256 | 1,024 | `(1, 512, 192)` |
| `maniflow_v3.yaml` | `--preset flowmatch`，等同 `sat` 和 `dqrise` | 128 | 160 | `(1, 256, 256)` |

**复测**　每组 3 拍、16 Hz、48×32 合成 RGB-D。对照同源在线特征、临时 Raw 和 Zarr 的三个开环窗口，允许动作补齐掩码。V2.1 与 V3 送入编码器的张量分别逐字节相同，随机初始化、固定种子、CPU 编码输出最大绝对差分别约 `4.77×10⁻⁷` 和 `1.19×10⁻⁷`。V3 用 `TinyViT` 替代视觉骨干。未加载训练权重或预测动作。

**两个检查都应保留**　`check_point_count` 检查采样和邻域所需的最低点数。改成 256 点，两者均达到各自下限，仍因不同于上述训练处理参数而在在线和开环检查中被拒。Real 继续保留 XYZRGB，按模型要求选列由 Policy 负责。保留 CLI 预设别名。

<a id="traceability"></a>
## 3. P2　控制调度、录制与回放审核

<a id="r4"></a>
### R4　输入健康时，异步策略仍可能长期没有新动作

**复测**　模拟 `PolicyRollout.run_control_tick`，使用真实调度器和 `PolicyWorker.collect`、模拟输入与提交。16 Hz，async，预测 8 步，每段执行 4 步，预取 1 步。每拍来源年龄 5 ms，手部预算 15 ms，反馈持续有效。推进 240 拍，即 15 秒。

| 场景 | 观察结果 | 根因 |
| --- | --- | --- |
| 预测年龄上限 250 ms，第一个 Future 一直未完成 | `prediction_pending` 4 拍、`prediction_expired` 1 拍、`discard_pending` 235 拍，臂保持提交 15 次。末尾仍在 `RESUMING` | [collect](../dexmani_real/deploy/model_interface.py#L60-L81) 在无服务回调时非阻塞返回。预测过期清了调度请求，但线程仍持有旧任务，[下一拍继续等待](../dexmani_real/deploy/rollout.py#L183-L213) |
| 年龄上限 70 ms，严格按拍点采样 | 240 拍均为 `prediction_expired`，预测请求 0 次，臂保持提交 15 次 | [首段准入](../dexmani_real/deploy/scheduler.py#L186-L201) 最早下一拍交接，本例需要严格超过 5 + 62.5 + 15 = 82.5 ms。[预检](../dexmani_real/deploy/preflight.py#L88-L98) 只告警 |

**边界复测**　同一时序把年龄上限改为 82,500,000 ns，仍为 0 个请求。再加 1 ns 就发出 1 个请求，随后进入未完成任务的等待路径。预取 1 步时，[预检的告警线](../dexmani_real/deploy/preflight.py#L88-L98)为 77.5 ms，未计入本例的 5 ms 来源年龄。两种情况的观测均正常，未进入[等待模型输入](../dexmani_real/deploy/rollout.py#L625-L655)的分支。默认单轮 [60 秒](../dexmani_real/configs/deploy.py#L9-L18) 可结束实验，[不限时选项](../dexmani_real/deploy/cli.py#L22-L43) 下没有这层兜底。复现中未出现旧预测被执行。第二种情况依赖相位，延迟到拍与较新的来源会改变首步预算。

**建议**　分别统计任务在途时长与连续无可行首步的拍数。前者按推理尾延迟确定截止，超时后丢弃迟到结果。后者记录观测年龄、交接时刻和预算，避免把尚未发起的任务报成推理超时。现有 5 秒是[关闭等待预算](../dexmani_real/deploy/model_interface.py#L137-L149)。丢弃结果不能终止已在执行的线程。保留[人工接管时对失效预测的隔离](../dexmani_real/deploy/rollout.py#L353-L368)，可保存纠正段，禁止交还失效策略。验证同步、异步和 RTC 的迟到成功、迟到失败及人工取消。

<a id="r3"></a>
### R3　示教配置检查漏掉了本拍的手部提交预算

[示教入口](../dexmani_real/teleop/collect.py#L39-L62) 经 [validate_robot](../dexmani_real/configs/real.py#L44-L49) 和 [TeleopConfig.validate](../dexmani_real/configs/teleop.py#L40-L57) 调用的 [周期检查](../dexmani_real/configs/teleop.py#L10-L15) 检查设备上界、周期与租期，遗漏“本拍能否容纳手部预算”。[submit_target](../dexmani_real/runtime/episode.py#L216-L241) 要求当前时刻加预算严格早于拍末。启用手部，按计划拍点或更晚到拍时，周期小于等于默认预算 [15 ms](../dexmani_real/configs/xhand.py#L44-L49) 就没有可用的联合位置提交窗口。[策略预检](../dexmani_real/deploy/preflight.py#L83-L98)已经拒绝这类配置。

**复测**　调用 `validate_robot`、`VRTeleoperator` 初始化及 `Episode.submit_target`，模拟时钟恰在计划拍点，忽略计算开销，旧租期和轮次时限均不额外收紧。每个配置输入 10 次非保持联合目标。

| 频率 | 周期 | 到达模拟发送入口 | 结果 |
| --- | --- | ---: | --- |
| 16 Hz | 62.5 ms | 10 | 有理论余量 |
| 65 Hz | 15.385 ms | 10 | 仅余约 0.385 ms，不能推定真机可用 |
| 1e9 / 15000001 Hz | 15,000,001 ns | 10 | 仅余 1 ns，只能证明不等号方向 |
| 1e9 / 15000000 或 1e9 / 14999999 Hz | 15,000,000 或 14,999,999 ns | 各 0 | 等号也被拒绝 |
| 67 / 80 / 83 Hz | 14.925 / 12.5 / 12.048 ms | 各 0 | 每拍 `insufficient_budget` |

另外，`servo_hz=5` 与联合目标 16 Hz 可通过 `validate_robot`。[伺服按独立周期运行](../dexmani_real/devices/arm/controller.py#L311-L342)，[下一联合发布须等前一伺服回包](../dexmani_real/devices/arm/protocol.py#L90-L106)，因而不能保证每拍连续提交。这里的 83 Hz 是仓内配置上界，不代表现场能达到的频率。

**建议与验收**　示教、策略和接管共用一次周期量化，启用手且有本拍截止时要求 `period_ns > submission_budget_ns`，验证等号两侧。要求连续联合提交时检查伺服名义吞吐能力。保留 [XHandProcess.submission_fits](../dexmani_real/devices/hand/process.py#L96-L103) 的动态读取占用和最早发送间隔。纯臂点动、禁用手部和[按实测期限提交的回放](../dexmani_real/replay.py#L209-L229)分别适用自己的时限。运行时另统计求解与实际写入耗时分位数。

<a id="r13"></a>
### R13　预测首步的提交期限和臂首次伺服的期限不同

[部署说明](policy_deployment.md#L70)和[配置](../dexmani_real/configs/deploy.py#L33-L36)说首步须在预测年龄内确认。[调度器](../dexmani_real/deploy/scheduler.py#L186-L212) 从最新输入行的最早来源算 `first_by_ns`。首步[提交期限和臂目标租期](../dexmani_real/deploy/scheduler.py#L150-L157)分开传递。[设备提交](../dexmani_real/devices/robot.py#L360-L395) 对照前者检查臂邮箱发布和父进程手确认。[臂线程](../dexmani_real/devices/arm/controller.py#L253-L298) 在开始首次伺服前检查租期和实测新鲜度。[Raw 审核](../dexmani_real/storage/hdf5_reader.py#L42-L71) 检查首条伺服是否成功，未要求其在预测年龄内完成。

**复测**　16 Hz、sync，预测 8 步，每段执行 4 步，特设预测年龄 56 ms。**所有时间统一从最早来源起算**　手关节插值端点在 0、33 ms，臂参考在 27 ms，控制拍在 36 ms，首步提交截止 56 ms，臂目标租期至 154.5 ms。运行 `align → ActionScheduler → Robot.send_action → ArmChannels → ArmController.tick`，保留 Ruckig，模拟输入、时钟和 SDK，检查 trace、Raw 和导出结果。

| 臂发布 | 父进程手确认 | 首条臂伺服开始 / 返回 | 结果 |
| ---: | ---: | ---: | --- |
| 39 ms | 45 ms | 46 / 48 ms | 提交完成，导出 `[0,1)` |
| 39 ms | 45 ms | 48 / 61 ms | 相同，回包晚于年龄上限 |
| 39 ms | 45 ms | 60 / 63 ms | 相同，开始也晚于年龄上限 |
| 39 ms | 56 ms | 未继续模拟 | 手 SDK 早已回包，父进程在截止时确认仍抛 `HandReplyLate` |

**建议**　明确 `max_prediction_age_s` 在首步准入时约束提交。按同一请求单列来源至臂发布、手部确认、首条伺服开始及回包的延迟。实际反馈到位另行统计。[`PolicyTrace`](../dexmani_real/deploy/results.py#L130-L154) 已合入伺服回执，但手部只有 SDK 回包时刻，可直接补记现成的 `hand_confirmed_ns` 和 `submit_by_ns`。若任务要求首次伺服也在期限内启动，先核算交接余量及手已写入、臂未获准时的部分提交处置。直接缩短整条目标租期会同时改变保持和下一拍交接。未据此推断默认 250 ms 发生超限。

<a id="r14"></a>
### R14　同一次手部写入可留下零回包时间和成功码

**影响故障追溯，未见该拍被回放接纳**　[XHand 写端](../dexmani_real/devices/hand/xhand.py#L384-L398)先填返回码，最后发布 `reply_ns`。[父进程](../dexmani_real/devices/hand/process.py#L236-L256)先读一次 `slot.reply_ns` 填时间，又读一次决定是否取返回码，最后再从共享槽核对。管道回执缺失时，[置 closing](../dexmani_real/devices/hand/process.py#L305-L318) 能阻止后续请求，已经进入 SDK 的调用仍可返回。

**复测**　使用真实 `SDKWrite` 共享数组和 `XHandProcess._exchange`，模拟写已开始、缺少管道回执。用行跟踪在指定读取前依次填入返回码 0 和回包时间 20。分别测首写和一次 CRC 后的第二写。下表时间为模拟刻度，最后两列按 [command_rows](../dexmani_real/storage/hdf5_writer.py#L16-L50) 编码。

| 写端发布的时点 | 故障事件中的 `(reply_ns, return_code)` | Raw 回包时间 | Raw 返回码 |
| --- | --- | --- | --- |
| 第一次读取前 | `(20, 0)` | 20 | 0 |
| 两次读取之间 | `(None, 0)` | 0 | 0 |
| 已经追加写记录后 | `(None, None)` | 0 | −1 |

6 例均关闭该通道，提交结果均为 `submission_unknown`。将中间一行的两种写入记录按相对时序写入临时 HDF5，读回均为 `hand_submission`，可回放区间为空。未测自然负载下的交错频率。

**双进程复核**　用 `spawn` 启动独立写端，实际调用 [`XHand._send_command`](../dexmani_real/devices/hand/xhand.py#L384-L406)，用模拟 SDK 阻塞到指定读点再返回。父进程走实际超时处理，模拟没有管道回复。首写与 CRC 后重试两种写入，分别模拟成功、CRC、过流三种返回码和三个发布时间，共 18 组。原读法中，两次读取之间发布结果的 6 组均缺失时间却保留了返回码。单次读取的内存变体同样 18 组，6 组时间与码齐全，12 组两者都缺失。两种读法的 36 组均为 `submission_unknown`。过流组单独核对了[告警写入](../dexmani_real/devices/hand/xhand.py#L414-L438)，没有因过流置停。此处使提交失败的是管道超时。

**建议**　在 `_record_writes` 内每个槽只取一次 `reply_ns`。该值非零才取返回码，创建同一份 `HandWrite` 供追加记录和末次匹配。即使未要求输出明细，也执行匹配。保留未开始写、时序矛盾、回包缺失和不匹配的处置。受控交错不能证明无同步时共享结构始终一致。迟到回包不能自动消除提交未知状态。

<a id="r10"></a>
### R10　封口与后台取序号交错，可能多写轮次以外的反馈

[后台写线程](../dexmani_real/runtime/record.py#L130-L137)在[排空前](../dexmani_real/runtime/record.py#L171-L183)先查看 `_end`，为空才逐路读末序号。[seal](../dexmani_real/runtime/record.py#L161-L182) 在另一线程独立读取。若第一次检查发生在封口前、读后几路序号发生在封口后，写线程会按更大的界限排空。后续再按 `_end` 排空无法撤回已写行。这个问题与 [R9](#r9) 的保存意图独立。

**复测**　在 `_sequences` 读完臂、尚未取手序号时插入 `seal()`。冻结值为臂 2、手 2、告警 0。随后把手序号推进到 3、告警推进到 1，原 `_drain` 仍追加手部第 3 行和第 1 条告警。用模拟流和写入器强制这个顺序，不能估计自然发生率。

**前次完整写盘对照**　两拍合成录制，真实 `EpisodeRecorder` 写线程、`SharedHistory`、HDF5 和 Zarr。用事件在写线程读完臂序号、取手序号前暂挂。主线程调用 `seal`，另写第 3 条手反馈与第 1 条独立过流告警，再放行。合成时钟以第 0 拍为起点，第 1 拍在 62.5 ms，告警在 127 ms。

| 对照 | 封口序号，臂 / 手 / 告警 | Raw 流行数与告警数 | 事件拍号 |
| --- | --- | --- | --- |
| 没有新增 | 2 / 2 / 0 | 2 / 2 / 0 | 无 |
| 封口前新增 | 2 / 3 / 1 | 2 / 3 / 1 | 1 |
| 封口返回后新增，写线程正在取序号 | 2 / 2 / 0 | 2 / 3 / 1 | 1 |

三组训练与回放可选区间、Zarr 导出范围均为 `[0,2)`。多出的告警虽挂在末拍，时间晚于该拍的筛选区间。已证实的是原始证据越界，未测现场发生频率，未证明标签错位。

**建议与验收**　借鉴 [ManiUniCon 单次取计数后复制][mu-read] 和 [DexRoam 停写再处置][dr-record]。由 `EpisodeRecorder` 内一个取上限的函数统一处理正常排空、封口和最后排空。用同一把短锁串行读取末序号与首次冻结，封口后只返回冻结值。`read_range`、编码、写盘和等待都放在锁外，无需改设备进程或共享缓冲。交换流顺序、重复封口、停机与写盘并发时逐路验证末序号。保留停机保持的回执和封口前告警，界外告警由会话记录。

<a id="r6"></a>
### R6　逐行审核不能发现所有跨行矛盾

**复测**　用 [R1](#r1) 的临时 Raw 按下表构造各组输入。这些是特意构造的异常输入和断段对照，没有证据表明正常录制会生成这类矛盾回执。

| 构造 | 当前结果 | 应保留的约束 |
| --- | --- | --- |
| 控制者和 `generation` 相同，槽号 0、2，计划时间和控制时间相隔 125 ms | 两拍在同一回放段，Zarr 形成一个连续两帧窗口 | 在线 [open_tick](../dexmani_real/runtime/episode.py#L171-L194) 遇到计划间隔不等于一拍或实时间隔大于 1.5 拍会标记断段。读端应识别漏标 |
| 两个紧邻联合目标，无保持插入。上一条臂首回执改为 72 ms，下一条已在 65.5 ms 发布 | 两拍仍均通过，导出和回放均取 `[0,2)` | [发布门槛](../dexmani_real/devices/arm/protocol.py#L90-L106) 要求前一目标首条成功回执先到。检查真实邮箱前驱和实际发布，不能仅看位置行 |
| 显式将第 1 拍起的 `generation` 加一，其余时序正常 | 三拍分为 `[0,1)` 和 `[1,3)` | 显式断段必须保留，即使时间相邻 |

**建议**　[读端分段](../dexmani_real/storage/hdf5_reader.py#L282-L290) 仍以 `generation` 和控制者为基础，在线、离线共用最小时间断层判定。可恢复的时间缺口切段并报告，矛盾回执不作为已确认监督或连续回放。只对同一流内实际发布的相邻目标查顺序，排除未发布尝试，区分独立手保持和能覆盖旧目标的臂制动。不要凭首条伺服返回晚于目标租期就判失败，当前设备准入检查的是开始时刻。

<a id="vr"></a>
## 4. P2　恢复计时与标定诊断

保持后的恢复授权见 [R18](#r18)。本节核对恢复计时和标定证据，手形映射与稳定性的实验见 [R8](#r8) 和 [R17](#r17)。

<a id="r5"></a>
### R5　设备停稳、VR 稳定和手部越界分别计时

**R5a　纯臂快速恢复是代码明确保留的例外**

[VRRecovery.observe](../dexmani_real/teleop/recovery.py#L113-L157) 已得到 `settled`，纯臂分支使用 `stable_since` 判断稳定区间是否覆盖腕包，启用手时才要求完整停稳。纯臂还检查[三个新腕包与至少 100 ms](../dexmani_real/teleop/recovery.py#L55-L82)。[ArmStandstillTracker](../dexmani_real/devices/arm/standstill.py#L11-L44) 的一般门槛是 [300 ms](../dexmani_real/devices/arm/protocol.py#L15)。

**复测**　保持已确认且已请求恢复，臂静止，16 Hz，反馈比观察早 5 ms，腕包早 1 ms，无拍间轮询。从第 0 拍算起，起始跟踪状态会改变首次就绪时间。

| 起点和检查路径 | 首次为真 |
| --- | ---: |
| 第 0 拍直接给 `ready` 传 `fresh`，隔离窗口本身 | 第 3 拍，187.5 ms |
| 从空 [VRFollower](../dexmani_real/teleop/follow.py#L137-L143) 开始，第 0 拍为 `gap`，随后为 `fresh` | 第 4 拍，250 ms |
| 独立将同一臂反馈序列从第 0 拍送入 `ArmStandstillTracker.observe` | 第 5 拍，312.5 ms |

187.5 ms 仅适用于首拍已为 `fresh` 的构造。三行分别测窗口条件、跟踪与窗口组合、完整停稳。它们都不包含真实制动耗时。保留或收紧纯臂窗口前，应在同一跟踪起点比较临界漂移、重复帧和失跟。这里未证实发生了错误恢复。

<a id="r5b"></a>

**R5b　两次越界之间已有合格样本，旧期限仍可能生效**

[`_hand_start_ready`](../dexmani_real/teleop/recovery.py#L168-L193) 首次发现手部实测超出操作范围时，设置 300 ms 的等待期限。只有再次调用并发现位置合格，或整个 `VRRecovery` 重置，才清除期限。[`ready`](../dexmani_real/teleop/recovery.py#L139-L157) 要求 VR 已稳定才会调用它。腕部移动期间，[`observe`](../dexmani_real/teleop/recovery.py#L113-L137) 能收到合格手部反馈，旧期限却仍在倒计时。异常会在[示教](../dexmani_real/teleop/episode.py#L56-L63)和 [DAgger](../dexmani_real/deploy/rollout.py#L152-L168) 结束本轮。

**复测**　用基线的 `VRMotionTracker → VRRecovery.ready`（配对逻辑现归 `VRFollower`），只模拟时钟、设备与输入。保持已确认且已请求恢复，16 Hz，从第 0 拍计。每拍臂手反馈早 5 ms，腕包和关键点早 1 ms，序号均推进，手形固定。SDK 下标 2 的实测取操作下限 ±0.001 rad，均在模型范围内，切换量小于[停稳容差](../dexmani_real/devices/hand/standstill.py#L8-L10)。下表的“移动”指第 7、9、11 拍腕部相对原位偏移 6 mm，其余拍回到原位。除首拍建立配对外，均为 `fresh`。

| 手部实测 | 腕部 | 结果 |
| --- | --- | --- |
| 一直合法 | 移动 | 第 6 拍已允许锚定，早于移手 |
| 一直越界 | 静止 | 第 6 拍开始等待，第 11 拍拒绝 |
| 一直越界 | 移动 | 第 6 拍开始等待，第 15 拍拒绝 |
| 第 0–6 拍越界，此后合法 | 移动 | 第 15 拍 VR 再次稳定，允许锚定 |
| 第 0–6 拍越界，第 7–14 拍合法，第 15 拍再越界 | 移动 | 第 15 拍立即报“持续越界”。两次检查相隔 562.5 ms，中间有 8 拍合法实测 |

**建议**　若要判定连续越界，用新鲜手部样本时间记录本段首个越界，合格样本清零，反馈中断后重新取证。可在 `observe` 消费同一次读数，保留提交前的起点复核。上表末行仍应保持等待，后续持续越界才拒绝。若实验意图是限制整个锚定等待，则从请求起点统一计时并明确报等待超时，避免仅因第一次检查越界而启动。两种做法均保留原位准入，不能把未通过的实测裁到边界后接管。这与 [R1 的过流告警](#r1) 无关。

<a id="r19"></a>
### R19　手眼标定恰好 10 组时跳过留一诊断

**复测**　[现有标定](../dexmani_real/configs/calibration/cameras.json#L586-L590)恰好 10 组，`leave_one_out=[]`。[正式求解](../dexmani_real/calibration/camera/hand_eye.py#L90-L108)要求至少 10 组，[留一诊断](../dexmani_real/calibration/camera/hand_eye.py#L111-L128)复用同一门槛，所以整个诊断跳过。用仓内姿态重新求解得到相同的 DANIILIDIS 外参，闭环 RMS 为 2.675 mm、0.569°。仅在独立的内存对照中允许诊断用 9 组拟合，10 折都能求解，留出位置误差最大 5.387 mm，转角最大 1.030°，拟合外参相对原文件的最大平移变化为 4.455 mm。单个留出误差和全量闭环 RMS 量纲相同、统计意义不同，不能据此否决当前标定。

**合成反例**　构造已知外参和固定标记的 11 组无噪声位姿。前 10 组只绕 Z 轴从 −45° 到 45° 等距转动，最后一组只绕 X 轴 6°。对最后一组标记位置单独加 4.187 mm 系统偏差。两组输入都通过[轴向激励](../dexmani_real/calibration/camera/hand_eye.py#L42-L54)。用实际 [`solve_and_save`](../dexmani_real/calibration/camera/session.py#L202-L253)，仅拦截输出文件写入及设备交互。

| 输入 | 全量闭环位置 RMS | 对已知相机平移的偏差 | 留一诊断 | 原代码到达保存调用 |
| --- | ---: | ---: | --- | --- |
| 11 组无偏差 | 约 0 mm | 约 0 mm | 10/11 可解，去掉唯一 X 轴样本即失败 | 是 |
| 仅最后一组带偏差 | 约 0 mm | 40.000 mm | 10/11 可解，成功折最大位置误差显示 0.00 mm | 是 |
| 上一组再加无偏差的 X 轴 −30°、Y 轴 30° | 1.091 mm | 1.130 mm | 13/13 可解，最大 4.187 mm | 是 |

复算可设相机在基座系 (0.4, 0, 0.9) m，绕 X 转 180°。末端位置 (0.4, 0, 0.2) m，标记在末端系平移 (0.03, 0.02, 0.08) m，旋转为单位阵。设 `d=(0,0,0.04)` m，给末组相机系标记平移加 `R_base_from_camera.T @ (R_x(6°) − I) @ d`。其余姿态都绕 Z 转，`d` 对它们不变。将基座系下的相机位置和末端系下的标记安装位置各加 `d`，仍能闭环。单独运行五种候选，四种通过质量检查且都有 40 mm 偏差，另一种未通过。这是合成数据中的反例，仓内样本没有独立的相机位置真值。

**建议**　把正式 10 组门槛留在正式求解入口，提取同一个数值求解函数给诊断复用，继续核对激励、有限值和刚体变换。报告中区分未运行和失败，列出失败的样本号及原因，给出成功折相对全量外参的变化。保留全量姿态和正式质量门槛，诊断结果不写回外参。

**保留组内一致性**　[ArUco 采样](../dexmani_real/calibration/camera/aruco.py#L91-L131)要求五帧至少四帧有效，并校验所有检出姿态的离散度。模拟检测角点，实跑投影、IPPE 和采样。四帧一致、第五帧漏检可用，第五帧也解出姿态但偏 6 mm 时整组拒绝，五帧一致偏 6 mm 又通过。漏检与检测出互相冲突的几何证据风险不同。保留组内一致性，系统偏差另由跨姿态诊断检查。[ManiUniCon 标记脚本][mu-marker]在首次成功后退出，作用是取得标记姿态，不能替代本地多姿态手眼标定。

<a id="r12"></a>
### R12　VR 标定的接收跨度不能证明有效内点覆盖了这段时间

[采集窗口](../dexmani_real/calibration/vr_heading.py#L109-L131) 按主机接收时间选包。[估计和保存](../dexmani_real/calibration/vr_heading.py#L36-L78) 要求至少 30 个有效方向、角度标准差不超过 2°，估计阶段先剔除水平分量过小和角度离群的样本。保存阶段记录全部输入的不同接收时刻数和跨度，但两者均不影响保存。默认 [TCP 服务端](../dexmani_real/configs/sensor.py#L31-L37) 所用的 [HTS SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/blob/56483cc3b1283d599d8eaa944cebc88b06e16f33/src/hand_tracking_sdk/transport.py#L306-L336) 对同一次读取完成的多行赋同一个接收时刻。

**复测**　直接运行 `estimate_heading → save_vr_transform`，结果只写入临时目录。给定 30 个沿 X 轴的单位前向，全部同向。第三、四组在它们之前 9 秒各加一帧。

| 输入 | 进入估计的内点 | 写出的 `receive_span_s` | 内点接收跨度 | 保存结果 |
| --- | ---: | ---: | ---: | --- |
| 30 帧，每帧相隔 300 ms | 30 | 8.7 s | 8.7 s | 通过 |
| 30 帧，同一时刻到达 | 30 | 0 s | 0 s | 通过 |
| 同批 30 帧，加一帧沿 Y 的离群方向 | 30 | 9 s | 0 s | 通过 |
| 同批 30 帧，加一帧竖直方向 | 30 | 9 s | 0 s | 通过 |
| 同批减到 29 帧 | 不足 30 | 无 | 无 | 拒绝 |

[仓内标定](../dexmani_real/configs/calibration/vr_transform.json)写有 720 个接收时刻、706 个内点、总跨度 9.986 s，文件没有保存内点时刻。上述极端情形不能据此归到这份标定上。

**建议**　从估计器带出内点掩码。分别报告收包、内点数和内点接收跨度，至少拦截内点零跨度的覆盖写入。相同接收时刻不等于相同物理帧。保留圆周角差和离散度检查，近竖直时的可辨性另测。[DexRoam 的水平投影][dr-horiz]可作几何对照。阈值需结合正常批量接收与[实际采样流程](hand_retargeting.md#对齐-vr-朝向)核定。

<a id="features"></a>
## 5. P3　开环复现、配置与算法取舍

模板身份、跟踪设置和深度单位见 [R7](#r7)。[在线入口](../dexmani_real/deploy/inputs.py)与[离线转换](../dexmani_real/dataprocess/conversion.py)应按同一可见范围取源，共用 [align](../dexmani_real/perception/alignment.py#L88-L147)、[RobotFeatures](../dexmani_real/perception/features.py#L84-L119) 和 [processing_metadata](../dexmani_real/perception/features.py#L145-L194)。先比来源序号、参考时间、控制者和历史行，再比张量。控制前使用的新鲜实测与模型对齐后的观测各有用途。

<a id="r11"></a>
### R11　开环训练窗口不能直接还原在线预取

[在线选动作](../dexmani_real/deploy/rollout.py#L241-L270)先将有效观测加入历史，即使本拍还在等预测。[模型线程](../dexmani_real/deploy/model_interface.py#L113-L132)按请求冻结这组行。[训练导出](../dexmani_real/storage/hdf5_reader.py#L268-L290)排除没有有效动作的行，[开环窗口](../dexmani_real/dataprocess/action_windows.py#L27-L54)按训练段首补齐。两种定义各有用途。当前 [PolicyTrace.requested](../dexmani_real/deploy/results.py#L116-L130) 只存请求槽、当拍时间和来源时间，不能据此直接读出使用过的历史行。

**前次对照**　使用关节、末端位姿、指尖、手云、两种触觉、RGB、内外参和场景云共十项观测，16 Hz，历史 3、预测 4、每段执行 2，异步和 RTC 预取 1。运行 `PolicyRollout._select_action`、调度器和 `PolicyWorker.predict`，以立即完成的任务和占位模型捕获输入，模拟选中后的成功提交，按 `policy_rollout` 生成 Raw。使用 `--supervision policy` 读回 `action` 与 `action_ee` 两种训练窗口。

| 模式 | 第 0、1、2 拍选中动作的（请求槽，段内下标） | 导出区间 | 第 2 拍新请求的历史行 | 按 Raw 第 2 行取开环历史 |
| --- | --- | --- | --- | --- |
| sync | (0,0)、(0,1)、(2,0) | `[0,3)` | 0、1、2 | 0、1、2 |
| async | 等待、(0,1)、(0,2) | `[1,3)` | 0、1、2 | 1、1、2 |
| RTC | 等待、(0,0)、(0,1) | `[1,3)` | 0、1、2 | 1、1、2 |

后两组第 2 拍既发出新请求，又使用第 0 拍请求的旧动作。新请求与开环窗口的 J1 分别为 `[0.01,0.03,0.05]` 和 `[0.03,0.03,0.05]` rad。经 `PolicyRuntime.prepare_observations`，8 项动态张量有差异，后两帧和内外参相同。同步对照 10 项全部相同。没有证据说明同一原始行的特征计算有误。

**建议**　沿用[开环对照](data.md#开环对照)评估同一训练窗口上的拟合。还原部署时，用 `request_slot` 找预测，用 `action_index` 找提交，在 trace 开启时补记冻结历史的 `control_ns` 序列和左侧补帧数，关联同轮 Raw。RTC 另记实际引导所用的旧请求、起点和 `delay_steps`。只存索引即可，关闭 trace 时不新增拷贝。没有对应原始流时标明不能重建输入。验收要覆盖等待、切换控制权及过滤过流后的断段，切勿给等待拍补造动作标签。

<a id="r16"></a>
### R16　两类等价配置被拒，另两类校验放错入口

**复测一　比较两边实际生效的处理参数**　保留归档的完整配置。只在比较副本中处理已证明的等价情况，不修改检查点或旧 Zarr。

| 现有条件 | 离线正反例 | 最小改法 |
| --- | --- | --- |
| [关闭去桌面时不检查余量](../dexmani_real/configs/perception.py#L24-L32)，[处理器](../dexmani_real/perception/pointcloud.py#L116-L132)也不读取，元数据仍将 `asdict(scene)` 整体放进 `config` | 同一三拍 Raw，`remove_table=False`，余量分别 10、60 mm。两份 Zarr 的关节、动作、1024×6 点云逐字节相同，段也相同。用前者的处理参数和 ManiFlow V2.1 布局，[部署](../dexmani_real/deploy/preflight.py#L111-L128)与[开环](../dexmani_real/dataprocess/action_windows.py#L33-L45)都拒绝后者。反例是启用去桌面，深度 0.50 m，平面 `z=0.46 m`，两者分别得到 1024 点、0 点 | 两端都明确关闭才在比较副本中去掉 `table_margin_m`。开关、启用时的平面与余量、工作区、点数和连通设置有变化仍拒绝。报出不同的子字段 |
| [Raw 转换](../dexmani_real/dataprocess/conversion.py#L30-L38)和 [alignment](../dexmani_real/perception/features.py#L171-L194)比对臂反馈频率原值 | `25.0` 与 `1 / (0.1 - 0.06)` 得到的 24.999999999999996 Hz，均是 40,000,000 ns。当前转换和兼容检查都拒绝。按实际周期比较后，三拍动作、关节数组逐字节相同 | [设备](../dexmani_real/devices/arm/controller.py#L28-L36)和[插值](../dexmani_real/perception/alignment.py#L28-L41)均按整数纳秒工作。两处比较复用 [sampling_clock_ns](../dexmani_real/utils/timing.py#L21-L26)。仅针对臂反馈，保留相机整型 FPS 和动作周期的独立约定 |

**内存对照**　仅替换比较函数，关闭去桌面且余量不同的例子通过部署预检，开环可读全部三窗。改工作区、点数或连通参数仍被拒绝。同周期的两种臂反馈频率放行，改变实际周期仍被拒绝。

**复测二　按操作验证参数**　以下模拟构造和离线预检，没有发点动或回放命令。

| 现有条件 | 离线正反例 | 最小改法 |
| --- | --- | --- |
| [纯臂也要求 `vr_max_pair_skew_s` 为正](../dexmani_real/configs/teleop.py#L40-L57) | 禁手、配对阈值为 0，构造 `VRTeleoperator` 失败。只在纯臂跳过这一检查后，10 拍单腕输入与默认同为 1 次 `gap`、9 次 `fresh` | [检查两路时间差](../dexmani_real/teleop/follow.py#L126-L135)只在启手时可达。随[手部初始化](../dexmani_real/teleop/teleoperator.py#L49-L61)验证，腕包时效、跳变和连接检查不动 |
| [回放预检](../dexmani_real/replay.py#L59-L72)和[点动构造](../dexmani_real/runtime/jog.py#L31-L43)都会验证[触觉校准采样、超时和触觉年龄](../dexmani_real/configs/xhand.py#L95-L121) | 分别设采样 1、校准超时 0、触觉年龄 0，三种都挡住不带校准操作的入口。内存移出这三处校验后，回放目标同为原 3×19 数组，点动可构造。非法串口速率、力矩参数、反馈年龄和关节速度仍被拒绝 | 将校准相关项放到支持 [T 键的会话](../dexmani_real/runtime/session.py#L230-L247)准备校准时核对。消费触觉的模型和导出仍需单独检查触觉年龄。这里的 0 是测试值，不赋予“禁用”含义 |

**三个容易误删的判断**

- 频率不能直接改用相对容差。[`same_control_period`](../dexmani_real/utils/timing.py#L11-L13) 以秒为输入，换算为 40,000,000 和 39,999,999 ns 的两个周期时仍返回真。两次反馈相隔 80 ms，J1 分别为 0、0.01 rad，取中点，前者插值为 0.005 rad，后者因超过两个周期返回 `alignment_arm_gap`。周期差一个纳秒也应保留此处拒绝。
- 校准有真实采样开销。默认 5 次拟合加 1 次独立验证，[每次先等 20 ms](../dexmani_real/devices/hand/xhand.py#L209-L243)。120 ms 能通过配置检查，却在实际校准入口必然失败。建议把已有的时间可行性检查前移到校准请求发出前，避免已[清空触觉缓存](../dexmani_real/devices/hand/controller.py#L149-L152)才发现预算不够。保留实际查询期限、无接触和残差检查。
- 不能一概忽略模型未选的字段。对三拍 `joint_state + point_cloud + action` 额外导出逐指合力，触觉全新时三个公共数组相同。让触觉时间停在首拍，[共同对齐](../dexmani_real/perception/alignment.py#L124-L147)使第二拍最早来源年龄从 10 增至 72.5 ms，第三拍因过期被剔除。只比较公共列会丢掉这种差别。保留对齐依据，按实际模型字段重新导出需要不同对齐的训练集。

<a id="r15"></a>
### R15　点数合格仍可能丢失整个小物体

[边缘筛选](../dexmani_real/perception/pointcloud.py#L24-L61)在局部深度跳变超过 30 mm 时要求上下左右都在 8 mm 同面带内，八邻中至少五个支持。[体素化与近邻筛选](../dexmani_real/perception/pointcloud.py#L64-L98)再按 5 mm 分箱，要求 12 mm 内至少六个其他体素，最后在剩余点上去掉少于 10 个点的连通分量。[生成点云](../dexmani_real/perception/pointcloud.py#L136-L150)以配置点数为目标，剩余非空且不足时循环补点，以下取 1024。四个条件连用，物体能否留下还取决于它与体素网格的相对位置。

**复测**　构造 160×100 的同轴无畸变 RGB-D，焦距均为 500 像素，主点 (79.5, 49.5)。相机在基座系 (0.4, 0, 0.6) m，旋转为 `diag(1,−1,−1)`。桌面 z=0，背景深度 600 mm，前景 500 mm，从零基像素 (50,50) 开始。用实际 `DepthProjector → PointCloudProcessor → RobotFeatures.image`，分别固定前景和仅平移一个像素。表中尺寸为宽×高。

| 前景 | 通过像素筛选 | 体素 | 密度后 | 连通后 | 最终不同 XYZ 数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16×16 原位 | 196 | 9 | 9 | 0 | 0 |
| 16×16 右移一列 | 196 | 12 | 12 | 12 | 12 |
| 80×6 原位 | 312 | 16 | 0 | 0 | 0 |
| 80×6 下移一行 | 312 | 32 | 28 | 28 | 28 |

**会改变训练段**　三拍依次放右移、原位、右移的小方块。经临时 Raw 写读与 DP3 导出，默认保留 `[0,1) [2,3)`，[严格缺帧模式](../dexmani_real/dataprocess/conversion.py#L122-L132)拒收该轮。再在 (10,10) 放固定的 30×30 前景，两种模式都保留 `[0,3)`，但小方块区域不同点数仍为 12、0、12。仅关闭连通分量筛选则为 12、9、12。在线[空云不可用](../dexmani_real/deploy/inputs.py#L84-L89)同样只能发现整帧为空。

**单项对照**　两轴各平移 0–4 像素，表中数值为 25 个位置中仍有前景的位置数。每列只改一项。关闭连通筛选使用 `min_component_points=None`，四邻及密度对照在内存中单独替换判据，密度门槛取 0。

| 前景 | 默认 | 仅去掉“四个正邻全支持”，保留八邻至少五个 | 仅关连通筛选 | 仅关六邻密度筛选 |
| --- | ---: | ---: | ---: | ---: |
| 16×16 | 21 | 25 | 25 | 21 |
| 80×6 | 15 | 25 | 15 | 25 |
| 13×13 | 0 | 16 | 25 | 0 |
| 8×8 | 0 | 0 | 0 | 0 |
| 30×30 | 25 | 25 | 25 | 25 |

**反向验证**　假设桌面没有物体，在深度图 (50,54) 人为注入 80×2 像素的错误近景带。当前结果为空。只去掉四邻全支持条件，仍要求八邻中至少五个支持，就能产生 28 个独立点并补至 1024 点。25 个平移位置中有 5 个会通过。间隔五个像素注入孤立噪点，两种处理都拒绝。内存切换该条件后，[处理参数](../dexmani_real/perception/pointcloud.py#L153-L174)完全相同，`check_processing` 也放行。现有参数只记录支持数，若改变规则，需显式记录边缘判据并核对旧检查点。

**取舍**　先在真实细条、遮挡边缘和空桌面上单测四邻条件。误留可接受时再删 `cardinal_count` 及单独累加。用现成的 `min_component_points=None` 单测连通筛选。关连通筛选不能找回被密度规则删掉的细条，删密度也不能找回不足 10 个体素的方块。保留[投影可见性](../dexmani_real/geometry/camera.py#L233-L280)和真实空云标记。离线统计补点前的独立点数、目标局部覆盖和背景误留，避免再加一个全局最少点数门槛。

**归档复核**　从[同一旧录制](#sample)直接读 553 张原生深度和相机参数，缺少随录桌面平面，关闭去桌面。颜色用零数组，只比较 XYZ。密度之后再做连通筛选，有 418 帧继续删点，全部帧额外删点中位数 8，P95 为 25。只关连通筛选，417 帧最终的 1024 个 FPS 源索引集合变化，按 553 帧计算，新增索引数中位数 12，最大 974。这里比较同帧同一体素数组的索引集合差，未逐位置比较序列，采样起点和候选变化会影响后续选点。没有物体真值，不能认定新增点都是有效前景或推算任务成功率。

[ManiUniCon 的反投影][mu-depth]与[边界筛选][mu-bounds-real]可作简化对照。取本地工作区中心和六个面中心，将边界重排为上游轴对顺序，上游严格开区间只留中心，本地[闭区间](../dexmani_real/perception/pointcloud.py#L132-L135)包含全部七点。不能把改变边界语义混进降噪消融。

<a id="r8"></a>
### R8　对捏竞争会受已排除手指影响，食指的两处限制不能互删

**复测　参与资格与排序使用不同的距离** [`_oppose`](../dexmani_real/teleop/retargeting/landmarks.py#L178-L212) 用含横向惩罚的 `effective` 算参与强度，却用所有原始 `gaps` 的最小值决定相对权重。横向偏移大于等于 42.5 mm 时，强度已经为 0，该指仍能成为竞争基准。归档 553 帧按绝对映射重算，9 帧出现最近指强度为 0、另有指强度大于 0。下标 116 的帧从食指到小指的间距为 71.4、72.9、63.0、62.4 mm，小指和无名指都被排除。食指强度 0.336，经最近指衰减只剩 0.036。

**最小反例**　在掌系用米输入，以下用 mm 描述。固定拇指，指向中指的分离量沿 X 轴 53，食指仅沿 Y 轴偏移 43 或 60，其余两指在释放范围外。两例食指强度均为零，中指强度均为 0.979。实际调用 `_oppose`，中指最终权重分别为 0.061、0.979，进入求解器的平方因子为 0.0037、0.959。只改变被排除指的距离即可产生这个差异，无需改变中指。这里只验证目标构造，未推断接触力或抓取结果。

**建议**　若保留自研对捏，先用同一有效距离决定强度和排序，另测相对接管的实际开度。把仅在非零强度指中取最小值作为对照，注意硬切换可能在释放边界产生跳变。扫描横向 42.5 mm 两侧、全指松开和两指交替最近的情况，报告目标连续性和释放延迟。若标准 VECTOR 已满足任务，直接移除此段竞争逻辑，避免再增加分支。

[对捏强度](../dexmani_real/teleop/retargeting/landmarks.py#L191-L211) 按相对最近指的间距差做指数衰减，[求解权重](../dexmani_real/teleop/retargeting/solver.py#L87-L95) 又平方。当两指基础强度均为 1，次近指比最近指远 10 mm，对指向量项的相对权重为 `exp(−2 × (10/6)²) ≈ 0.00387`。本段有 60 帧至少两指的 `effective` 都小于 50 mm，且其中两指的原始 `gaps` 相差至少 10 mm。其他位置、方向和姿态项仍在起作用，不能据此认定三指抓握失败。用双指、三指、横向掠过和完全松开分别统计指尖误差、错误吸合和释放延迟。

**修正原索引中的“食指中立位约束重复”**

[绝对目标构造](../dexmani_real/teleop/retargeting/landmarks.py#L158-L176)截断 `posture[1]`，改变姿态和 FK 指尖目标，仅在没有相对锚时做。[求解器](../dexmani_real/teleop/retargeting/solver.py#L48-L54)把下标 3 的内区下界提到 0，[每拍实际下界](../dexmani_real/teleop/retargeting/solver.py#L165-L187)还取它与已提交值的较小值，允许保持或退出原有边缘姿态。两处相同的常量服务不同阶段。

**独立复测**　从 HOME 建立首个参考，按 62.5 ms 等间隔输入[同一归档](#sample)的 553 帧，绝对映射，每步用候选模拟成功提交。331 帧的原始 `posture[1]` 为负。每项从相同起点重跑整段，比较最终 12 关节命令与原实现。统计包含前序变化的累积影响。

| 内存中单独移除 | 任一关节绝对差大于 0.0001 rad 的帧数 | 全段最大绝对差 | 下标 3 小于 −0.0001 rad 的帧数 |
| --- | ---: | ---: | ---: |
| 目标构造的零截断 | 318 / 553 | 0.06166 rad | 0 |
| 求解器的中立位下界，保留一般关节余量 | 311 / 553 | 0.07589 rad | 221 |

可以统一中立位参数的定义。若要改变侧捏范围，需单独比较两种作用以及相对接管，不能把任一删除列作等价清理。以上只测关节候选，未测接触效果。

<a id="r17"></a>
### R17　人手稳定与相对映射稳定可能给出不同判断

[VRAnchorWindow](../dexmani_real/teleop/recovery.py#L44-L82)相对窗口首帧检查原始指尖 2 mm、姿态和末节方向各 5°。实际[相对锚定](../dexmani_real/teleop/retargeting/landmarks.py#L57-L71)会按链长缩放拇指，长指用姿态和机器人 FK 构造位置，[对捏](../dexmani_real/teleop/retargeting/landmarks.py#L158-L199)只在相应条件下介入。稳定的人手输入、相同的求解目标与设备停稳是三个问题。

**复测**　取[归档首帧](#sample)为 A，单独改一处得 B，点号从 0 起。固定腕姿，16 Hz 交替输入 A、B 共六拍。另用 A 和配置 HOME 建相对锚，比较下一拍输入 A 或 B 的 `propose_target`。两次用相同起点和时钟，将优化时间上限放宽至 0.5 s 以隔离耗时。这里只比较候选，未提交。

| 只改人手点 | 窗口判定 | 变化传到哪里 |
| --- | --- | --- |
| 无名指 13–16 整体沿 X 平移 3 mm | 六拍均不通过 | 张开手、对捏权重为零。姿态、方向和本地指尖目标相同，原始解、滤后解和候选关节差均为 0 |
| 拇指点 1 沿 Z 移 5 mm | 第四拍起通过 | 三项原始检查值均无变化。拇指链长改变，映射目标差 2.149 mm，最大候选关节差约 0.021° |
| 无名指点 15 沿 Z 移 4 mm | 末节方向差 8.876°，六拍均不通过 | 默认方向权重下最大候选关节差 0.365°。仅将 [`direction_weight`](../dexmani_real/configs/teleop.py#L74-L80) 置零，三种解差均为 0，窗口仍拒绝 |

**归档边界**　逐一重开 550 个连续四帧窗口。16 个满足腕姿条件，其中 5 个只被指尖条件拦下，1 个通过全部 VR 条件。把 HOME 设为固定机器人参考时，起始行 491 的原始指尖最大变化为 2.410 mm，映射后为 1.338 mm。起始行 492 则为 1.892 和 2.318 mm。两行手部实测都低于操作下限，均无法作为真实接管起点。该段含主动动作，不能据此估计误拒率。

**建议**　若目标是检验新零点的稳定性，先离线用同一实测参考比较窗口内 [`XHandGeometry.targets`](../dexmani_real/teleop/retargeting/landmarks.py#L158-L176) 的向量与对捏权重，无需逐帧解优化。方向项只在参与求解或有独立跟踪质量依据时作为硬条件。姿态仍驱动长指 FK，不能随姿态损失权重一起关闭。保留骨段合法性、手腕时效、设备停稳和[最后一帧重新核对起点](../dexmani_real/teleop/recovery.py#L139-L166)。若要求操作者保持整手静止，就把它列为独立实验要求，避免用“目标不稳定”解释所有拒绝。

**更换算法时复审这条建议**　单独运行 [DexRoam 的向量构造][dr-ref]，改用本地 21 点索引，前两例的最大向量差为 3 mm 和 0 mm。若改为直接跟随五条人手向量，无名指变化将进入目标。[EgoSteer 获取人手和机器人两份参考][ego-capture-hand]后[按关节差更新][ego-delta]，归一化手套从 0.65 到 0.70、机器人起点 0.30 时，运行该分支得到 0.30 到 0.35。可以沿用其明确两份参考的做法，本地仍需完成从关键点到关节目标的转换。

<a id="current"></a>
## 6. 从调用链到目录方案

以下是从入口追到关键决策的路径。箭头表示调用或数据传递，跨进程处单独标明。

| 入口或步骤 | 目前的主要路径 |
| --- | --- |
| `collect_teleop` | `teleop.collect → teleop.episode → teleop.follow → teleop.teleoperator`，后者调用腕姿、IK 和重定向 |
| `run_policy`、`run_policy_with_dagger` | `deploy.cli → evaluate → rollout`。自主阶段由 `rollout` 调用 `inputs`、`scheduler`、`model_interface` 和 `actions`。人工接管由 `rollout` 管理控制权，走 `teleop.follow → teleop.teleoperator` |
| 两条在线路径 | `runtime.episode.submit_target → Robot.send_action` |
| `replay_episode` | `replay → Robot.send_action` |
| `keyboard_jog`、`calibrate_camera` | `runtime.jog → Robot.send_action` |
| 设备提交 | `Robot` 通过臂邮箱和手部 RPC 分别交给两个设备进程 |
| 采集与导出 | `runtime.record → storage.hdf5_writer → Raw`。`export_zarr` 使用 `storage.hdf5_reader`、`dataprocess.conversion` 和 `perception` |
| `hoi/*` | `dataprocess` 组织模板生成、重建和跟踪标注，需要时调用 `cordvip_geometry` |

在线调度器与模型线程由 `PolicyRollout` 协调。回放和点动直接调用设备提交入口，故只在 `Episode` 内添加的校验不会覆盖所有模式。目录中其余角色见[文件去向](#mapping)。

**依赖复核**　对工作区主包、脚本与测试共 133 个 Python 文件解析 AST，包括函数内导入和相对导入，排除纯 `TYPE_CHECKING` 分支。主包内 463 条模块依赖合并为 76 条跨一级目录依赖，两个层级都未发现环。此检查不覆盖动态导入和第三方包初始化。

| 共享机制 | 实际依赖 |
| --- | --- |
| [动作含义](../dexmani_real/perception/features.py) | `ACTION_SEMANTICS` 与 `action_metadata` 同处，Raw 读写端和 Zarr 导出共用。存储依赖感知，感知无需导入存储层 |
| [标量与计数](../dexmani_real/utils/validation.py) | 配置和时钟共用校验。[配置值序列化](../dexmani_real/utils/io.py)与 JSON、YAML 写入同处。点云模块只依赖所需的点云参数 |
| [策略布局](../dexmani_real/perception/policy_layout.py) | 开环窗口和部署预检共用字段及对齐校验。导入开环 API 无需加载部署、传感器进程或推理后端 |
| [键盘点动](../dexmani_real/runtime/jog.py) | 标定和点动共用设备控制。[轨迹回放](../dexmani_real/replay.py)单独管理历史目标与回放时钟 |

<a id="target"></a>
### 备选目录方案（基线评审）

以下目录树与迁移表保留原设计讨论。实际工作区只合并职责或修正依赖，入口以[上表](#current)和[实施记录](#implemented)为准。

设计原则是先找到实验入口，再按所需行为深入一层。`runtime` 只放多个实验共用的运行机制。只有一个入口使用的编排留在该入口旁。

```text
scripts/                         原脚本名与参数保留
dexmani_real/
  experiments/                   组装及运行一项实验
    teleop_session.py            多轮示教、操作员与设备装配
    teleop_episode.py            单轮示教
    policy_cli.py                普通策略和 DAgger 共用的命令行
    policy_session.py            多轮评估、模型与设备装配
    policy_episode.py            单轮策略、控制权交接
    replay.py                    真机回放
  runtime/                       会话、单轮、时钟、采样、关闭和共用点动
  teleop/                        VR 跟随、跟踪、锚定、腕姿与手部映射
  deploy/                        预检、模型线程、输入、动作、调度、在线跟踪和结果
  control/                       臂 IK 与臂手回位
  devices/                       操作授权、联合提交、反馈与设备接口
    arm/  hand/  vr/             各设备协议、驱动及进程
  perception/                    对齐、特征、模型布局、点云与手物几何
  data/
    raw/                         录制、文件发布、格式、读写和标注存取
    hoi/                         离线重建、模板生成与跟踪标注
    conversion.py  export_zarr.py  action_windows.py  visualize_episode.py
  calibration/                   相机、桌面和 VR 朝向标定流程
  geometry/                      坐标、模型、运动学、投影和采样
  configs/                       参数、实验配置与标定文件
  ui/                            键盘、音频和显示
  utils/                         计时、校验、进程通信、原子写入与日志
  paths.py                       安装路径及资产位置
```

**依赖方向**　`experiments` 可以调用 `deploy` 与 `teleop`，两者均不回调实验入口。`runtime` 可使用 `data.raw`，后者初始化时不加载导出器、模型和可视化后端。以下为迁移时应避免的依赖，实际导入、进程启动及安装行为在实施后再验。

| 想省去的重复 | 错误的依赖方向及后果 | 保持单向的改法 |
| --- | --- | --- |
| 两个 VR 入口传请求和映射 | `runtime.episode` 在运行时导入 `teleop.teleoperator`。跟随层还要读取 `runtime.observation`，产生 `runtime ↔ teleop` 包级环 | [候选](#vr-step)给出请求和映射，实验入口传值，`Episode` 只组装一次录制记录 |
| 收尾结果在两层拼装 | `data.raw.files` 从 `data.raw.recorder` 导入结果类型，形成两个模块互相导入 | `RecordingCompletion` 随[文件处置](#merge-owners)迁移。录制器只消费结果 |
| 臂回执列名和类型重复 | `devices.commands` 从 `data.raw.schema` 取列定义，同时 Raw 依赖设备命令，形成模块环 | [四个回执字段](#data-simplify)随设备命令定义，文件层决定持久化顺序与版本 |

<a id="mapping"></a>
### 文件去向与兼容边界

下表覆盖基线主包的全部实现文件。路径相对 `dexmani_real/`，省略 `.py`。同一行的花括号按顺序对应。建议分开做路径迁移、职责调整和算法替换，以便逐次对照。

| 基线位置 | 备选位置 | 谁负责什么 |
| --- | --- | --- |
| `teleop/{collect,episode,replay}` | `experiments/{teleop_session,teleop_episode,replay}` | 多轮示教、单轮示教、独立回放各有一个入口 |
| `deploy/{cli,evaluate,rollout}` | `experiments/{policy_cli,policy_session,policy_episode}` | CLI、资源生命周期、单轮状态转换分开。普通策略和 DAgger 仍用一个执行循环 |
| `teleop/jog` | `runtime/jog` | 点动与标定共用。保留标定等待松键再采样的逻辑 |
| `deploy/dagger` | `teleop/follow` 和 `experiments/policy_episode` | 拆开 VR 跟随与人工接管权限，迁移后删除空转发层 |
| `deploy/{model_interface,vision}` | `deploy/{worker,hoi_worker}` | 分别持有推理、在线物体跟踪的在途任务 |
| `deploy/{results,trace}` | `deploy/results` | 可选合文件。结果摘要和逐拍明细有不同输出条件，保留两个类型 |
| `deploy/preflight` | 原位及 `perception/policy_layout` | 抽走 `check_policy_layout`、`check_processing` 及其纯数据依赖。设备、执行预算和跟踪资源留给预检 |
| `runtime/record` | `data/raw/recorder` | 单次录制的排队、封口和失败传播。`RecordingCompletion` 随文件处置移到 `data/raw/files` |
| `storage/{episode_manager,hdf5_reader,hdf5_writer,schema,hoi_annotations}` | `data/raw/{files,reader,writer,schema,hoi_annotations}` | 文件发现和发布、读取与审核、写入、格式、标注持久化。`ACTION_SEMANTICS` 随 `perception/features` 维护 |
| `dataprocess/{templates,reconstruction,annotation}` | `data/hoi/` 下同名 | 离线操作与在线跟踪分开。共用的几何计算仍在 `perception/hoi` |
| `dataprocess/{action_windows,conversion,export_zarr,visualize_episode}` | `data/` 下同名 | 开环检查、对齐和特征、写训练集、看原始轮次各有明确入口 |
| `configs/validation` | `utils/validation` 和 `utils/io` | 标量与计数校验、归档值转换分别由对应工具负责 |

**保留在原目录的文件**　下表中的“保留”针对职责位置。内部仍有可合并的逻辑，尤其是 `retargeting`，见[算法取舍](#algorithms)。

| 目录 | 文件 |
| --- | --- |
| 包根、`configs` | `paths` 及 `configs/{calibration_io,control,deploy,perception,real,sensor,teleop,xarm7,xhand}` |
| `calibration` | `calibration/{table_plane,vr_heading}`、`calibration/camera/{aruco,hand_eye,session}` |
| `geometry`、`control` | `geometry/{camera,kinematics,pose,robot_model,sampling}`、`control/{homing,ik}` |
| `devices` | `devices/{authority,camera,commands,robot,state}` |
| `devices/arm` | `devices/arm/{controller,process,protocol,standstill,trajectory,xarm7}` |
| `devices/hand`、`devices/vr` | `devices/hand/{controller,feedback,process,standstill,xhand}`、`devices/vr/{preprocessor,streamer}` |
| `runtime` | `runtime/{episode,lifecycle,observation,session,streams}` |
| `teleop` | `teleop/{follow,recovery,teleoperator,wrist}`、`teleop/retargeting/{landmarks,solver}` |
| `deploy`、`perception` | `deploy/{actions,inputs,scheduler}`、`perception/{alignment,features,hoi,pointcloud}` |
| `ui`、`utils` | `ui/{audio,image,keyboard,pointcloud,realsense}`、`utils/{io,ipc,log,timing}` |

[监督来源与控制者对照表](#raw-select)保留在 `dataprocess/__init__.py`。公开的 [iter_action_windows](data.md#开环对照) 沿用 `dexmani_real.dataprocess.action_windows` 导入路径。

**仓库外围**　脚本路径全部保留。

- `scripts/` 下的 `collect_teleop`、`run_policy`、`run_policy_with_dagger`、`replay_episode`、`keyboard_jog` 接到新入口。`calibrate_camera`、`calibrate_table_plane`、`calibrate_vr_heading` 保持独立。
- `export_zarr`、`visualize_episode`、`hoi/{annotate_episodes,generate_hand_template,prepare_task,sample_template}` 跟随数据模块改导入。`tools/{check_xhand,view_realsense}` 继续独立诊断，避免为诊断启动完整机器人。

标定 JSON、模型、手模板、音频和两份 URDF 的网格引用随安装验收。物体资源由 `--task-dir` 指定。`third_party/cordvip_geometry` 继续独立管理依赖及权重，使用跟踪功能时才加载相关后端。

<a id="simplify"></a>
## 7. 精简清单

<a id="modules"></a>
<a id="local-complexity"></a>
<a id="simplify-list"></a>
### 哪些职责值得合并

“本仓额外承担”只指与已核对的参考路径相比，范围限定在[列出的版本](#references)。参考项目缺少某条检查，不能证明本仓可以删掉它。

| 基线中的重复逻辑 | 只保留一个决策入口 | 必须独立的事项 |
| --- | --- | --- |
| [预热和取数](#initial-payload)跨类转发，线上线下反复推导字段 | `PolicyRollout` 决定是否要载荷，`RobotFeatures` 推导需求 | 录制附加需求、模型输入和离线深度 |
| [示教与专家接管](#vr-step)各自解释相同的跟踪结果 | 在现有跟随逻辑内共用采样、建锚、求解，`VRTeleoperator.commit` 更新参考 | 重发、主动离合、恢复权限和专家计数 |
| [请求和截止](#tick-owner)在选步、解码、提交处重复计算 | 调度器选预测和步，`Episode` 合并本拍截止，设备核实写入 | 新目标租期、取消检查、设备写前最后一次核实 |
| [设备证据](#hand-evidence)在父进程、子进程、Raw 层多次解释 | 设备侧解释回包和故障，Raw 只审持久化的证据 | 实测、停稳、恢复和提交成功 |
| [收尾](#wait-and-close)用布尔开关穿过会话层 | 入口说明关闭顺序，录制器等写完，`EpisodeFiles` 处置文件 | 丢弃、故障报告和发布成功 |
| [Raw 与训练](#raw-select)各有一张控制者表 | 读端审核回执，导出器按监督口径选行 | DAgger、重发、回放、段首填充与标注回补 |

本节按当前代码说明职责和保留的区别。原评审的模拟记录用于说明边界，等价精简时执行的对照见[验证记录](#implemented)。

<a id="initial-payload"></a>
### 7.1 只在策略侧决定预热取数

[策略准备](../dexmani_real/deploy/rollout.py)按 `not self.model.warmed_up` 决定是否读取预热载荷。控制拍只在无需等待时取完整载荷。[公共准入](../dexmani_real/runtime/episode.py)保留 `after_ns`，在录制开始后等待新的关节样本。

[PolicyInputs.read](../dexmani_real/deploy/inputs.py)在等待期间仍检查场景云。普通 RGB 与物体云数组按需读取，HOI 元数据保留来源帧与请求序号。参考 [EgoSteer 的快照][ego-snapshot]和[首帧组装][ego-bootstrap]，本仓另保留可见序号截断和段首补帧。

<a id="replay-selection"></a>
### 7.2 回放只查找一次所属段

[load_trajectory](../dexmani_real/replay.py)从 [replay_ranges](../dexmani_real/storage/hdf5_reader.py) 读取互不重叠的非空区间，按控制代次、来源和设备回执分段。

- 有 `--rows` 时仍拒绝同时给段号。用 `segment = next((i for i, (a, b) in enumerate(segments) if a <= start < end <= b), None)` 一次取回段号。只在 `segment is None` 时拒绝，段号 0 有效。
- 未给行区间时，仅有一段且未指定段号才默认选 0。拒绝仍无段号的请求，校验 `0 <= segment < len(segments)` 后直接取 `segments[segment]`。保留[命令行](../scripts/replay_episode.py#L13-L31)默认离线检查以及 `--check` 与 `--execute` 互斥，后续来源、实测、限位和步长核对不变。

<a id="skip-check"></a>
### 7.3 只收窄长跳拍分支

现有[唯一调用处](../dexmani_real/deploy/rollout.py#L136-L165)中，首拍调度器为空。其后跳过 `k > 0` 拍时，计划时刻相差 `(k + 1) × dt`。[open_tick](../dexmani_real/runtime/episode.py#L171-L194) 标记断段，调用方在进入 `_policy_tick` 前已经清空计划和待接续请求。[设备周期](../dexmani_real/devices/robot.py#L207-L221)与[调度周期](../dexmani_real/deploy/scheduler.py#L65-L87)来自同一个 `control_hz`，预检使最大年龄为正。因此长跳拍条件成立时，原式中的 `scheduler.active` 已为假。

因此 [`_policy_tick`](../dexmani_real/deploy/rollout.py#L176-L182) 在这里仅判断 `skipped * dt_ns >= max_age_ns`、`phase == "RUNNING"` 且存在上一目标。拍内等待与交接中的 `scheduler.active` 仍有意义。验证首拍延迟、丢一个槽、达到年龄上限和剩余租期不足四类输入。

<a id="arm-approval"></a>
### 7.4 准备和回位直接选用已有授权方法

[ArmProcess._request](../dexmani_real/devices/arm/process.py#L160-L207) 在请求开始时选定[授权方法](../dexmani_real/devices/authority.py)。准备选 `motion.streaming_allowed`，HOME 选 `motion.operation_current`。每次检查都先调用 `motion.hand_safety.require_ready()`，再用 `allowed(cancel_epoch)` 读取当时的授权。只缓存方法，不缓存结果。

**复测**　模拟发送前、两次等候、取回回复四个时点的停止、撤销、退出、急停与手部故障，两类请求和三类回复共 192 组，返回或异常、取消清理和通道退役选择一致。成功回复时仅置普通停止，HOME 正常返回，准备会进入取消清理。撤销代次则两者都失效。恢复前后仍分别检查手部状态。

<a id="vr-step"></a>
### 7.5 示教与接管共用跟随，分开决定失败后的动作

[VRFollower.follow](../dexmani_real/teleop/follow.py)负责配对、腕姿连续性、锚定与候选求解。[VRTeleoperator.get_action](../dexmani_real/teleop/teleoperator.py)根据是否已有提交的腕姿选择起点或跟随路径。

1. **建锚后直接返回**　臂用 `step.command`。启手才调用 `propose_start`，由 `reanchor` 决定绝对或相对模式，起点异常仍抛 `StartPoseRejected`。`anchor_mode` 只在这里填写。
2. **已有参考才求解**　先算手，再解臂。手拒解直接返回，臂拒解时丢弃刚算出的手估计。实测落后导致的 `WristTrackingLost` 仍单独上报。保留 `TeleopAction`，拒解后重发仍需要本拍的 `ik_step` 和请求腕姿。
3. **共用提交，限制重发来源**　[submit_vr_target](../dexmani_real/teleop/follow.py) 统一向 `Episode.submit_target` 传递请求、锚定方式、来源行和截止时间。[示教](../dexmani_real/teleop/episode.py)拒解时，只有已有提交且参考仍允许等待，才能沿用上次的命令和截止时间。[专家接管](../dexmani_real/deploy/rollout.py)拒解在提交前就转入重新锚定，不得重发策略目标。保留拒解原因，见 [R18](#r18)。

求解后复查手部反馈，提交中仍可能收到 `HandFeedbackGap`。两处都标记 `skip("hand_feedback")`。示教调用 `pause_tracking`，接管回到 `TAKEOVER_PENDING`。若提交返回 `None`，只标记缺口，再按剩余租期决定是否暂停。仅完整提交后更新参考。

<a id="vr-commit"></a>

**联合参考**　[VRTeleoperator.commit](../dexmani_real/teleop/teleoperator.py) 持有腕姿、IK 和手部参考。`clear` 同时清理三项。[手部求解器](../dexmani_real/teleop/retargeting/solver.py)只持有 FK、优化器和约束，显式接收参考并返回候选。
- 先验证完整提交和两路时间，再写回三项。重发只更新实际命令与设备时间，保留腕姿和旧 `HandEstimate`。求解后取消不推进任何参考。`HandEstimate` 同时记录原始解、滤后解和样本时间，`HandReference` 还要知道限速后的实际目标与 SDK 回包时间，[两者仍分开](../dexmani_real/teleop/retargeting/solver.py#L25-L41)。纯臂路径仍延迟导入手求解器。

<a id="joint-command"></a>

**连续起点**　[decode_action](../dexmani_real/deploy/actions.py#L38-L66) 走正向判断，[首次修正](../dexmani_real/deploy/rollout.py#L310-L329)和[连续限速](../dexmani_real/devices/robot.py#L274-L313)走反向判断。三个地方都在问最后一条完整提交是否带手目标。由 [CommandStream](../dexmani_real/devices/commands.py#L21-L32) 提供只读的 `last_joint_submission`。只看紧邻的完整提交，首步、纯臂或制动返回 `None`。解码和最终提交分别按当时证据核查，保留 [R2](#r2) 所述偏差检查的扩展位置。

在 [提交入口](../dexmani_real/runtime/episode.py#L216-L275)把 `arm_expires_ns`、`stream_from`、`initial_state` 写成显式参数，删除 `**kwargs` 的转发和反查。点动和回放直接走设备入口，所以联合提交检查留在 `Robot`。

<a id="confirm-hold"></a>

**保持确认**　[示教](../dexmani_real/teleop/episode.py#L184-L210)和[策略](../dexmani_real/deploy/rollout.py#L399-L423)共用“尝试手保持、确认后记事件”。各自计算期限和刷新条件，保留未确认、禁手和失败的区别。确认有回包与过流恢复分别报告，见 [R1](#r1)。

<a id="policy"></a>
<a id="tick-owner"></a>
### 7.6 开拍、预测接纳和提交截止

**示教内层以 `due` 表示是否到拍**　[run_control](../dexmani_real/teleop/episode.py) 按实际到达的槽开拍。例如周期 62.5 ms，晚到 189.5 ms 时，本拍前移 187.5 ms。内层仍在拍间检查离合和反馈。

- 外层算一次 `due = now_ns >= planned_ns`，按它开拍，内层接收 `now_ns, *, due`，与[专家分支](../dexmani_real/deploy/rollout.py#L153-L159)一致。离合仍优先处理。用 `must_pause = interrupted and not waiting`，仅在 `not due and not must_pause` 时提前返回。保留过期检查后再暂停，拍间中断仍能制动。1,536 组组合对照的跳过、暂停、停止、保持和跟随调用一致。
- [Episode.open_tick](../dexmani_real/runtime/episode.py#L171-L194) 从上一拍代次或首拍的 0 加 `int(broken)` 得到本拍代次。保留 `gap_pending`，处理首拍前和两拍间多次中断。576 条四拍序列覆盖有无录制、相机、显式中断、跳拍与实际间隔恰好或超过 1.5 周期。2,304 个结构化拍逐字节相同。策略首拍可能已在槽 2，示教第一拍仍是槽 0。不要把两者都改成按已录行数编号。
- [EgoSteer 的控制权代次][ego-queue]用于丢弃晚到结果。这里的 `generation` 标记采样断段，`epoch` 管运动授权，`request is pending` 管在途预测。只去掉同一个数的两处存储。

<a id="prediction-owner"></a>

**请求接纳**　[ActionScheduler.resolve](../dexmani_real/deploy/scheduler.py) 仅在接纳当前请求时返回原对象。[同步等待](../dexmani_real/deploy/rollout.py) 只在返回对象与在途请求相同时重选步。作废预测仍可进追溯文件，不得推进动作游标。原评审复测三种模式各 264 组，包含作废、异常和跨拍。

<a id="tick-deadline"></a>

**统一截止计算，保留多次检查**　[Episode.tick_deadline](../dexmani_real/runtime/episode.py) 取本拍结束、试次结束、旧目标到期及额外期限中的最早时刻。计算期间可能发生取消或反馈变化，提交前仍须复核。

| 谁决定 | 保留的输入与结果 | 删掉或收回的计算 |
| --- | --- | --- |
| `ActionScheduler.select_ready` | 像 [ManiUniCon 的动作窗口][mu-schedule]一样集中选步。`SelectedAction` 传 `prediction_by_ns = min(plan.step_by_ns, plan.deadline_ns)`，另传 `arm_expires_ns` | 不在选步结果里提前合入旧目标和本拍期限。保留调度器在失效与交接时读取 `targets` |
| `PolicyRollout` | [场景云](../dexmani_real/deploy/rollout.py#L196-L205)用 `tick_deadline()` 再扣预算，同步等待传 `pending.first_by_ns`，解码前和 [IK 后](../dexmani_real/deploy/rollout.py#L284-L309)传 `selected.prediction_by_ns` | 删 `selected._replace`、手写轮次比较和各处重复拼拍末。`ActionDecision` 同时返回本拍动作与下一请求的能力保留 |
| `Episode.submit_target` 与 `Robot` | 非制动走 `tick_deadline(submit_by_ns)`。[设备](../dexmani_real/devices/robot.py#L235-L246)另核新租期、[手反馈时效和确认](../dexmani_real/devices/robot.py#L347-L394) | 删非制动分支里再拼一次 `planned_ns + period_ns` 的逻辑。拍间制动沿用独立期限，不要求已经开拍 |

**复测**　16 Hz、8 步预测、执行 1 或 4 步、手部预算 15 ms。经配置解析和实际调度器创建预测，控制时钟、读写进度和设备提交由模拟提供。sync、async、RTC 各 1,728 组，原实现与候选路径的检查期限、选择、跳过、模拟提交和租期一致。918 组通过解码前检查，其中 594 组提交，180 组到轮次上限，144 组失去提交余量。另测 18 组制动和普通调用。若轮次只剩 15 ms 加 1 ns，解码多用 1 ns 就应跳过，即使同步末步给出的新臂租期仍有 375 ms。这也是[不能用臂租期代替确认期限](#r13)的原因。

<a id="wait-and-close"></a>
### 7.7 等待任务和关闭会话

[PolicyWorker.collect](../dexmani_real/deploy/model_interface.py) 和 [PolicyInputs._scene](../dexmani_real/deploy/inputs.py) 共用 `wait_for_task`，按单调时钟的绝对纳秒期限判断。先看完成状态，再服务停止与接管，最后看期限。调用方读取结果，区分任务内部 `TimeoutError` 与等待超时。模型没有服务回调时非阻塞轮询，场景云仍等待。中断的模型任务留待回收，取消或过期的场景结果不进缓存。原评审使用模拟 Future 和 12 ms 预算，模型 420 组、场景 210 组。长时间无进展另见 [R4](#r4)。

**两种收尾顺序**　[ExperimentSession.close_devices](../dexmani_real/runtime/session.py) 负责设备和传感器，两个入口按各自的依赖顺序回收任务。

| 入口 | 由该入口保留的顺序 | 扁平化会漏掉什么 |
| --- | --- | --- |
| [TeleopSession.close](../dexmani_real/teleop/collect.py#L140-L170) | 内层 `try/finally` 关设备后收录制，外层 `finally` 归并错误、报告并关闭音频 | 注入 `episode.close_recording` 向外抛错，若与音频清理平铺在同一 `finally`，后者不再执行 |
| [PolicySession.close](../dexmani_real/deploy/evaluate.py#L278-L328) | 关设备后收场景和模型，末轮接纳或登记迟到错误，再收录制、报告和保存摘要 | 一律在基类关设备后立即收录制，会遗漏末轮推理失败。摘要保存失败后的再次 `finish` 还要计入写盘错误 |

**复测**　每个入口各 60 组模拟关闭，核对调用顺序、错误阶段和返回或抛错。保留嵌套清理，即使内层抛错也能继续外层。

<a id="recording"></a>
<a id="merge-owners"></a>

**录制收尾**　[EpisodeRecorder.finish](../dexmani_real/runtime/record.py) 锁存首次保存决定，等待写线程，并缓存最终处置结果。等待中断后重入时，HDF5 保留封口时的原因，轮次摘要纳入收尾阶段的错误。

- [EpisodeFiles.finalize](../dexmani_real/storage/episode_manager.py) 统一写轮次摘要、发布或丢弃 Raw、保留独立故障报告，并返回 `RecordingCompletion`。发布被中断时按 inode 核实是否已经改名成功。
- 丢弃且独立提交故障报告写失败时，保留 `failed / submission_failure_write`，明确报告缺失。不擅自保留已丢弃的 Raw。决定时点和冻结上限分别按 [R9](#r9)、[R10](#r10) 处理。

<a id="hand-evidence"></a>
### 7.8 XHand 回执、故障和停稳

1. **一次写入只解释一次**　[`_exchange`](../dexmani_real/devices/hand/process.py#L274-L359)保留请求次序、取消、通道退役和清理。先按 [R14](#r14) 处理重复读，再让 `HandHold`、`CommandSubmission` 共用手反馈时间、写入列表和确认结果。保留不同目标来源与编号。LeFranX 的[布尔返回与按错误文本处理 CRC][lf-crc]无法表达本仓迟到或未知回执。
2. **父子进程共用 XHand 故障判定**　[HandSafety](../dexmani_real/devices/authority.py) 共享告警策略和两类故障时间，优先报告过流，再报告保持失败。恢复时刻下界取两者的较晚值。父进程和设备进程仍各自在执行前读取锁存状态。
3. **停稳时间归跟踪器**　[HandStandstillTracker](../dexmani_real/devices/hand/standstill.py#L13-L50) 已知何时重建锚点、清空样本和首次满足停稳。`confirmed_ns` 保存首次确认时刻。`reset()` 或判定不稳定时清零，首次稳定记 `observed_ns`，后续稳定帧不刷新。`observe` 保持布尔返回。[控制器](../dexmani_real/devices/hand/controller.py#L40-L49)只决定何时观察和重置，[恢复时](../dexmani_real/devices/hand/controller.py#L69-L80)核对按键先后并在重写前重置。`reset` 仍保留上次查询时间，重复包不能重新计数。

**停稳对照**　故障后第 10、110、210、310 ms 发起查询，各在 5 ms 后观察到。满足驻留的查询时间是 310 ms，控制器首次看到结果是 315 ms。按 B 早 1 ns 被拒，恰好在 315 ms 可进入恢复写。使用同样的查询间隔，[HOME](../dexmani_real/control/homing.py#L89-L106)从首包被观察到才计时，下一合格查询是 410 ms。不要合并驻留门槛、确认时刻和按键时刻。10,240 次构造观察和 160 组控制器恢复模拟中，原逻辑和候选的布尔判定、样本数、确认时刻及恢复写选择一致。[VR 恢复](../dexmani_real/teleop/recovery.py#L113-L137)继续读取布尔结果，机械臂还有速度约束，不合并两种设备的跟踪器。

<a id="raw-select"></a>
### 7.9 Raw 审回执，导出器选监督

**两槽回执**　[RawReader.rejection](../dexmani_real/storage/hdf5_reader.py) 分开核对臂首次伺服和手部 SDK 写入。CRC 重试属于同一命令的第二次写入，`resend` 是新控制拍重发上一目标。[当前配置](../dexmani_real/configs/xhand.py)最多重试一次。增加重试槽须同步修改 Raw 格式及判定。

| 共同条件 | 无重试 | 有重试 |
| --- | --- | --- |
| 首写起点为正，臂发布 ≤ 首写起点 ≤ 首次回包。父进程确认严格早于提交截止 | 首码 0，首次回包 ≤ 确认，第二槽起点、回包和码恰为 `(0, 0, −1)` | 首码为 CRC，首次回包 ≤ 重试起点 ≤ 重试回包 ≤ 确认，重试码 0 |

用原函数与两个布尔掩码对照 78,400 组两槽边界值和 2,592 组原因组合，逐行结果与类型相同。保留首因从高到低的顺序，缺动作时看跳过原因，其次看未完成阶段、臂未确认、过流、手未确认或未启用。告警证据单独保留。仅对通过行检查目标有限性。这里审查已有日志，在线 [SDK 写入与重试](../dexmani_real/devices/hand/xhand.py#L347-L382)仍按当时预算执行。

**监督来源**　参考 [DexRoam 的格式选择][dr-schema]，[来源表](../dexmani_real/dataprocess/__init__.py)统一维护监督组、采集来源和控制者。[导出器](../dexmani_real/dataprocess/export_zarr.py)负责选行，[CLI](../scripts/export_zarr.py)和[开环检查](../dexmani_real/dataprocess/action_windows.py)共用组名。

1. 在 `ZarrExporter` 内一个选行函数确定控制者。导动作时按 `self.supervision` 查表，错组直接拒绝。只导观测时普通轮次不按动作过滤，DAgger 仍查 `human` 组。不要用 `policy` 覆盖该例外。
2. `_reviewed_stop` 专管中断、审核前缀和失败拍界限。需要监督时复制 `reader.rejection`，只在尚合格的行上依次标记 `resend`、`other_owner`。随后用 `outside_prefix` 覆盖前缀外的行。回放仍消费原掩码，无需导入训练层。
3. 在特征剔除前算 `expert_ratio`，分母为整轮拍数。实际写出的区间仍由最终 `keep` 与控制者、断段共同决定。来源字符串、Raw 中的字节值和 Zarr 元数据保持原样。

**对照结果**　4,320 组来源、控制者、重发、回执、前缀和中断组合，原因、统计及报错一致。再在临时目录生成三种来源的五拍 Raw，分别导观测或观测加动作，各选两种监督。原实现和内存候选的 9 组成功输出逐数组比较内容、形状、类型和元数据均一致，另 3 组均因监督组不符拒绝。DAgger 五拍依次为策略、专家、专家重发、专家、臂未确认的策略，只取 `[1,2)` 和 `[3,4)`，专家占比 0.4。

<a id="field-choice"></a>
### 7.10 统一字段选择，保留不同的来源条件

[RobotFeatures](../dexmani_real/perception/features.py) 和[模型校验](../dexmani_real/perception/policy_layout.py#L68-L96)共用关节来源和相机时钟定义。末端姿态允许使用臂手联合对齐的数据，指尖位置必须有臂和手两路实测。动作 FK 只用已提交目标。`rgb`、`depth` 表示输出字段，`need_rgb` 还包括场景云取色。[PolicyInputs](../dexmani_real/deploy/inputs.py) 叠加录制和设备需求。

| 容易合错的组合 | 应保留的差别 |
| --- | --- |
| 只有相机常量 | 需要相机配置，模型无逐帧相机时钟。仅内参无需手眼外参。无录制且无 VR 时，取参后可关闭传感器，见[设备启动](../dexmani_real/deploy/evaluate.py#L194-L223) |
| 只录 RGB-D，模型读关节 | 设备增加两路，模型参考时间和输入键不变。录制可选外参与模型必需外参的区别见[预检](../dexmani_real/deploy/evaluate.py#L132-L144) |
| 场景云不输出 RGB | 仍需取色。[图像处理](../dexmani_real/perception/features.py#L127-L143)与[导出选帧](../dexmani_real/dataprocess/conversion.py#L109-L119)共用 `rgb or scene`，不通过 `processor is not None` 反推需求 |
| HOI 只输出物体云 | 在线跟踪需要 RGB-D。离线有位姿或已录物体云时只需绑定相机来源，不必解码图像。叠加 RGB 时按跟踪来源配图 |
| 离线只导 depth | 使用深度时钟，无需读彩色视频。不能照搬在线的 `depth_enabled` |

<a id="data-simplify"></a>

**重复计算的归属**　臂首条伺服回执的四个字段由设备命令定义，Raw 决定列序和格式。触觉列由手反馈模块根据通道给出。相机射线旋转在 `geometry/camera` 共用纯函数，保留方向、精度和遮挡处理。HOI 由感知层定义模板身份与处理参数，转换层按实时云、因果标注或回补标注选择来源。

<a id="camera-source"></a>

**相机原生流**　标注、读回、视频解码、预览与导出都取 [RawReader](../dexmani_real/storage/hdf5_reader.py) 校验过的相机行。跟踪用 `sequence` 和 `timestamp_ns` 标记来源，用 `available_ns` 判断当时能否使用。只在 [hoi.h5 读写边界](../dexmani_real/storage/hoi_annotations.py#L94-L105) 组装 `camera_timing` 和 `observation_ns`。彩色帧按[原始帧号与 PTS](../dexmani_real/storage/hdf5_writer.py) 去重。纯深度与 RGB-D 共用 `depth_frames` 校验后按需读取，纯深度不解码视频。

**标注时只保留一份直接观测掩码**　[逐物体跟踪](../dexmani_real/dataprocess/annotation.py#L44-L81)将 `direct` 初始化为全假，在每个非空帧完成后立即写 `direct[i] = valid[i].all()`。该行已含新鲜度，后续回补可改过去的 `valid`，不得改过去的 `direct`。删逐物体置 `observed=False` 和末尾再拼 `observed & fresh`。[选源](../dexmani_real/dataprocess/annotation.py#L84-L113)复用同一份 `indices`，写 `source = np.where(held, anchor, indices)`。过期帧本来全无效，修补遇到过期占位会停止，保持也要求当前帧新鲜，可直接取 `valid[source]`。修补清单只需排除被整帧保持覆盖的 `sequence[held]`，无需收集整轮保留序号。

**为何还要区分修补与保持**　两个物体，帧间隔 50 ms，首序号 4051。第 0 行完整，第 1 行第二物体靠回补，第 2 行仍缺该物体。真实来源行依次是 `[0, 1, 0]`，第 2 行不能拿第 1 行做保持锚点。因此保留导出器的 `last_use` 和按最后一次使用释放图像的逻辑，也保留[重新打开标注时的同段、时效与位姿核对](../dexmani_real/storage/hoi_annotations.py#L46-L73)。以模拟跟踪器构造单、双、四物体共 1,321 组序列，32,153 帧的调用顺序、位姿、有效性和来源记录一致。31 组经临时 `hoi.h5` 读写并复核转换使用的相机序号。未运行视觉后端。

<a id="batch-rows"></a>

**按候选行分批**　[对齐结果](../dexmani_real/dataprocess/conversion.py#L20-L80)保留 Raw 行号、相机来源和每拍拒绝原因。[feature_batches](../dexmani_real/dataprocess/conversion.py#L135-L184)只遍历候选拍，连续行用切片取列。相机按视频顺序解码，回补帧可以跨批复用。空场景在每个引用它的控制拍上记为 `pointcloud_invalid`，严格模式直接拒绝该轮。

[导出器](../dexmani_real/dataprocess/export_zarr.py#L152-L212)按候选数预留容量，用最终拒绝原因统计剔除并切分连续段。整轮读写和关闭成功后才登记段边界、来源、桌面标定与物体布局。[RawReader](../dexmani_real/storage/hdf5_reader.py#L365-L381)为预览和导出还原每拍的跟踪来源。对实时物体云，先取相机序号，写出时[按批索引原始点云](../dexmani_real/storage/hdf5_reader.py#L216-L220)。回放只取所选段的关节列。

**离线对照**　用模拟视觉输入对照 1,024 组稀疏选行、重复帧、回补及空场景，输出行号、深度值和严格模式报错一致。另用 4,096 拍重复引用一份实时物体云，剔除其中三分之一，2,731 行输出逐字节一致。用 `tracemalloc` 从对齐到分批转换测得峰值由 50.20 MiB 降至 3.09 MiB。原始流已在内存中，测量范围不含读盘、Zarr 写入或整进程内存。

**删除前核对隐式调用**　[Pink 约束](../dexmani_real/control/ik.py#L112)、[键盘监听器覆写](../dexmani_real/ui/keyboard.py#L196-L229)、文档公开的 `iter_action_windows` 和[经 partial 调用的臂生命周期检查](../dexmani_real/devices/arm/controller.py#L196-L228)都不能只按仓内直接调用次数判断。已移除无调用的 SRDF 路径常量，资产和打包规则保留。

<a id="references"></a>
## 8. 四个参考项目的复用边界

“直接用”限于输入、输出和状态时机都匹配的函数或库组件。“适配”需调整坐标、索引、单位、限位或提交时机。“借鉴”仅指决策方式。以下依据固定提交中的具体路径，不对四个系统整体作等价判断。

| 项目与提交 | 可复用的部分 | 移植前要解决的问题 |
| --- | --- | --- |
| LeFranX [a39906e][lf-config] 与[重定向子模块][lf-submodule] [664abe2][lf-yaml] | **适配** 右手 DexPilot 配置、关节和指尖名称、30 mm 投影参数 | YAML 掌根为 `base_link`。核对[坐标转换][lf-map]、[下标 3 取反和缺名处理][lf-index]。已有掌系时不叠加转换。[双设备发送][lf-pair]两个分支都按臂、手顺序调用，不能提供原子确认 |
| EgoSteer [robot-stack 5af0c63][ego-switch] | **离线对照** 姿态编码与 [Ruckig](#keep)。**借鉴** 切换时清队列、[接纳预测前核对控制者][ego-queue] | [手套相对关节][ego-delta]与 HTS 关键点的输入含义不同。其[定时器先弹出再发布][ego-pop]，本地保留成功提交后推进参考 |
| ManiUniCon [85c6f2e][mu-tasks] | **共用已有依赖** Pink `FrameTask` 和 `PostureTask`。可复用[一阶低通递推][mu-filter]，另测 [Pink 阻尼任务](#damping) | [IK 包装][mu-ik]用 XYZW 且原地积分，本地用 WXYZ 并推迟提交。[点云取色][mu-rgbd]依赖图像对应关系，本地需要投影和遮挡核对 |
| DexRoam [e539387][dr-yaml] | **直接用函数体** [双索引向量计算][dr-ref]。**适配** [标准优化器][dr-config]，用[按关节名重排][dr-map]核对本机顺序 | 上游[25 点][dr-layout]和[外层角度输出][dr-send]不能直连本机 21 点、弧度接口。核对[异常退回旧解][dr-optim]与[投影状态][dr-project] |

**两种配置共用求解实现**　逐文件核对了 LeFranX 子模块的[优化器][lf-solver]、[配置构造][lf-builder]和 DexRoam 的[优化器][dr-project]、[配置构造][dr-config]。固定版本中，`optimizer.py` 与 `retargeting_config.py` 各自文本相同。两套默认配置不能算两份独立实现的交叉验证。后续只选一套依赖，记录实际参数和适配差异。本次比较用已安装的 `dex-retargeting 0.4.6`，[项目依赖](../pyproject.toml)未声明此包。

<a id="reuse-check"></a>
### 8.1 核对向量计算和点序

**复测**　单独运行 DexRoam 的 `make_xhand_retarget_ref_value`。本地 `hand_shape` 提供掌系米制向量，先按本机点号重建输入。只使用向量计算，不导入整个双手流程。

| 输入和索引 | 函数输出 | 能替代的计算 |
| --- | --- | --- |
| 腕原点、拇指到小指五个指尖组成 6×3。起点 `[0,0,0,0,0,2,3,4,5]`，终点 `[1,2,3,4,5,1,1,1,1]` | 9×3，先腕到五指，再长指到拇指 | 与本地 [`VECTOR_MAP`](../dexmani_real/teleop/retargeting/solver.py#L18-L22) 作用于同一五指向量的结果转成 `float32` 后，553 帧逐值相同。相对双精度最大分量差小于 7.45×10⁻⁹ m |
| 21 点掌系，腕点为零，指尖 4/8/12/16/20，采用 [DexPilot 五指默认索引][dr-indices] | 15×3。取末五行再接前四行与上面的九行逐值相同 | 直接传完整 15 行给 DexPilot。另六行是长指之间的向量。无需另写配对枚举 |
| 本机 21 点直接用 [DexRoam 默认索引][dr-yaml] | 访问 24 越界 | 用于验证配置。五向量 VECTOR 用第一行方案的前五对，或按 21 点定义配置五对 |

输入为人手掌系向量时，表中验证的是索引、方向、精度和单位。现有 [`XHandGeometry.targets`](../dexmani_real/teleop/retargeting/landmarks.py#L158-L176) 还会合成指尖并处理对捏，[本地梯度](../dexmani_real/teleop/retargeting/solver.py#L110-L113)用 `VECTOR_MAP.T` 回传。保留现有损失时无需替换这张小矩阵。

<a id="vector-config"></a>

**九向量配置**　以 `W` 表示 `right_hand_link`，`T/I/M/R/P` 表示 [本机五个指尖 link](../dexmani_real/geometry/robot_model.py#L33-L39)。`target_origin_link_names` 取 `[W,W,W,W,W,I,M,R,P]`，`target_task_link_names` 取 `[T,I,M,R,P,T,T,T,T]`，人手索引按[六点输入的九对下标](#reuse-check)构造。比例 1，`normal_delta=0.008`、`huber_delta=0.02`。

<a id="vector14-config"></a>

**把末节方向交给同一套配置**　这是在标准 VECTOR 上试验的本机配置。保留九对连杆，追加五对，每对从末关节所在连杆到指尖。起点按拇指至小指依次为 `right_hand_thumb_rota_link2`、`right_hand_index_rota_link2`、`right_hand_mid_link2`、`right_hand_ring_link2`、`right_hand_pinky_link2`。终点依次为 `[T,I,M,R,P]`。在本机 URDF 上验证过，末节连杆原点到指尖的向量等于 FK 单位方向乘[末节长度](../dexmani_real/geometry/kinematics.py#L76-L82)，逐分量误差小于 10⁻¹² m。

| 输入 | `target_link_human_indices` 的两行 |
| --- | --- |
| 21 点，直接用末节骨段 | 起点 `[0,0,0,0,0,8,12,16,20,3,7,11,15,19]`，终点 `[4,8,12,16,20,4,4,4,4,4,8,12,16,20]` |
| 已有 `HandTargets`，11 点 | 起点 `[0,0,0,0,0,2,3,4,5,6,7,8,9,10]`，终点 `[1,2,3,4,5,1,1,1,1,1,2,3,4,5]` |

等长末节以 `指尖 − 对齐后的单位方向 × 机器人末节长度` 得到末节点。21 点版只在临时副本替换 3、7、11、15、19，11 点版依次放腕原点、五个目标指尖、五个末节点。原始 HTS 观测保持不变。最终选定一种输入后只保留一套下标。

### 8.2 只有求解成功码还不能提交

[序列构造器][dr-seqlim] 会把模型限位写给求解器，[`set_joint_limit`][dr-bound] 默认向两侧各放宽 0.001 rad。本机 [操作下限](../dexmani_real/configs/xhand.py#L31-L35) 和[每拍重定向内区](../dexmani_real/teleop/retargeting/solver.py#L168-L175) 还各有用途。例如 SDK 下标 3 的模型下限为 −0.174，序列初始化后求解器是 −0.175，从 HOME 出发时，重定向下限为 0 rad。

**前次对照**　用归档首帧的掌系向量、HOME 初值、SDK 顺序、固定关节为空，关闭滤波。VECTOR 取五向量、比例 1.2、Huber 0.02、正则 0.008。DexPilot 取十五向量、比例 1、进入和退出均 30 mm。下表为候选解单关节最大超出量，单位 rad。各次 NLopt 状态均为 3。

| 写入边界及返回方式 | 比较基准 | VECTOR | DexPilot |
| --- | --- | ---: | ---: |
| 默认模型范围并向外放宽，`retarget` | 本机操作范围 | 0.001000 | 0.020481 |
| 每拍动态内区，默认放宽，`retarget` | 动态内区 | 0.001000 | 0.001000 |
| 动态内区，`epsilon=0`，`retarget` 转 `float32` | 动态内区 | 1.35×10⁻¹⁰ | 9.21×10⁻⁹ |
| 动态内区，`epsilon=0`，底层 `opt.optimize` 双精度 | 动态内区 | 0 | 0 |

第一行两者都被 [`validate_hand_target`](../dexmani_real/geometry/robot_model.py#L122-L134) 拒绝。第二、三行仍在本机操作范围内。另将九向量 VECTOR 和十五向量 DexPilot 的评估上限设为 1，二者均返回有限向量，状态为 5，本地[收敛判定](../dexmani_real/teleop/retargeting/solver.py#L119-L127)会拒绝。[上游包装][dr-optim] 遇到 `RuntimeError` 还可返回旧解。**建议只接到目标函数和底层优化器**　初始化后逐次写入动态边界并显式置 `epsilon=0`，捕获本次异常，核对本次状态、损失、解和期限。保留双精度解，未提交时回退投影与滤波状态。不能为接入库而放宽设备校验。现有实现并未调用这个上游包装。

**配置易错点**　[`from_dict`][dr-overrides]先把主字典中的索引转成数组，再应用覆盖项。覆盖时传整数数组。[序列封装][dr-seq]还会维护自己的初值，需与动态边界同步。[`low_pass_alpha=0`][dr-lowpass]仍会建滤波器并保持首帧，不能用来关闭滤波。构造 VECTOR 与 DexPilot 时[传入的参数不同][dr-config]，记录实例实际值。下节只在指定边界内比较原始解。

<a id="objective5"></a>
### 8.3 目标函数和梯度的核对

**复测**　`dex-retargeting 0.4.6`，五向量 VECTOR，首帧掌系向量，SDK 关节顺序，操作上下限中点作上次解，下标 1 增加 0.1 rad，Huber 阈值 0.02 m。中心差分步长 `10⁻⁶`。原评审里的 0.013432 需要指定比例 1.2 才能复现。

| 比例 | 正则系数 | 解析梯度 | 中心差分 | 绝对差 |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.008 | 0.011062 | 0.009462 | 0.001600 |
| 1.2 | 0.008 | 0.013432 | 0.011832 | 0.001600 |
| 1.2 | 0 | 0.011832 | 0.011832 | 约 1.6×10⁻¹² |

差值等于 `2 × 0.008 × 0.1`。固定源码的 [VECTOR][dr-gradient] 与 [DexPilot][dr-dpgrad] 都在梯度里加正则，返回的标量没有对应的平方项。上表只对 VECTOR 做了差分。采用前需核对实际版本，避免重复添加正则。

**受限等价**　仅在关闭对捏、方向和姿态损失、同一双精度五指目标、同一初值、比例 1 和相同 Huber 阈值时，才比较[本地五项和](../dexmani_real/teleop/retargeting/solver.py#L91-L117)除以 5 与[库的均值][dr-mean]。本地正则 0.06 对应 0.012，前提是标量与梯度都含正则。这一换算不适用于默认重定向或十四向量。

### 8.4 适合做离线对照的函数

以下为前次独立函数对照。保留本机已有的短实现和数据边界，无需增加整套上游依赖。

| 参考函数 | 实测结果与采用范围 |
| --- | --- |
| EgoSteer [`rot_matrix_to_6drot`][ego-batch] 和 [`homo_matrix_to_trans_6drot`][ego-trans] | 用 553 个臂目标做本机 FK。将两段输出拼接，在单帧、整批、额外批次维度与整批 `float32` 下均与 [`encode_eef_pose`](../dexmani_real/geometry/pose.py#L73-L75) 逐值相同。只用于编码互检，解码时仍须拒绝退化输入 |
| ManiUniCon [`iter_episode_bounds`][mu-ends] | 在临时 Zarr 中，`[2,5,8]` 正确拆出 `[0,2)、[2,5)、[5,8)`。`[2,2,1]` 仍会产生空区间和逆序区间。仅用于遍历通过校验的数据，保留本机 [`source_row_ranges`](../dexmani_real/dataprocess/export_zarr.py#L279-L291) 与累计终点，避免把导出行当作 Raw 行 |
| LeFranX [`ensure_safe_goal_position`][lf-cap] | 用 [R2](#r2) 的五个相对目标与固定实测，示例上限 25°，标量和逐关节字典均返回 10、20、25、25、25°，伴随告警。可对照计算偏差，直接接入会把请求改成另一目标。保留原请求和拒绝理由，避免把裁剪值当作示教、模型或回放原值。25° 仅为算例 |

**补帧**　[ManiUniCon 的时间索引][mu-align]可以用后来样本补过去空槽。[DexRoam 的长度插值][dr-time]也不保留每一帧实际可见的时间。在线与开环只在各自的段首补帧，保留可见序号上界和 [R11](#r11) 的请求历史。原始缺口不制造新标签。

源文件附带的许可文本见 [LeFranX][lf-license]、[EgoSteer][ego-license]、[ManiUniCon][mu-license]、[DexRoam][dr-license] 和[随附重定向库][dr-opt-lic]。本文只做对照，未引入第三方代码。

<a id="algorithms"></a>
## 9. 算法对照与替换顺序

<a id="sample"></a>

**共同样本**　只读本地 `episodes/pick_cube/episode_20261221_212221/data.h5`。文件 SHA-256 为 `aab82bdb266a82e5ee994e17ab859990303efa9010b74e6184517ae0974c523c`。这是一次 16 Hz、553 帧的历史录制，未纳入 Git，缺少当前版 `control/ticks`。直接读取数组做几何和数值对照。所有“提交”均为离线模拟，不用这份旧数据证明当前采集、回放或真机抓取有效。

<a id="ik"></a>
### 9.1 IK 先拆重试与精修，再做二级目标消融

[当前求解器](../dexmani_real/control/ik.py#L313-L412) 在末端任务之外还计算零空间方向、段首臂形、自运动置信度、局部权重、奇异阻尼和速度偏好。[外层](../dexmani_real/control/ik.py#L425-L486) 最多两次 QP，每次最多尝试六种缩步。代价参数相互影响，难以从一条拒绝记录判断哪个偏好在起作用。

**复测方法**　用归档首个臂目标锚定，按原旋转标定和默认 `map_wrist` 映射 553 帧腕姿。以上一解作理想实测，使用 `control_ns`、`action_arm_publish_ns` 调用 [prepare_step](../dexmani_real/control/ik.py#L238-L269) 和 [commit](../dexmani_real/control/ik.py#L175-L183)。仅统计锚定后的 552 次更新。位置为 FK 对滤后目标的欧氏距离，姿态为相对旋转角。

| 同一任务、约束与缩步规则 | 位置 P95 / 最大值，mm | 姿态 P95 / 最大值，° | 拒解数 |
| --- | ---: | ---: | ---: |
| 当前最多两次 QP | 1.056 / 10.351 | 0.568 / 5.596 | 0 |
| 只解一次 | 2.413 / 8.530 | 1.296 / 8.823 | 0 |

本段所有更新都接受两次全步。单步的位置误差最大值较小，但两个 P95 更大，关节轨迹相对完整解最大差 26.68°。若把零误差锚定帧也算进去，完整解位置 P95 为 1.054 mm。这解释了前稿的两个数字。把归档臂关节目标直接做 FK 再求解属于另一项试验，不能混在这张表里。

<a id="ik-branch"></a>

**保留两次求解机会**　[ManiUniCon 的单步][mu-ik]便于看清 Pink 求解与积分。本地 [solve](../dexmani_real/control/ik.py) 的 `try_step` 统一候选线性化限制、`_pink_step` 与六档真实 FK 验收。外层分别处理重试和精修。

```python
current = try_step(first, jacobian)
if current is None:
    current = try_step(first, jacobian, retry=True)
    if current is None:
        return IKResult(qpos=None, reason="ik_no_progress")
elif current.error >= IK.goal_tolerance:
    refined = try_step(current, self._linearize(current.q))
    if refined is not None:
        current = refined
```

重试沿原误差等比缩小请求并去掉部分次任务，复用首个线性化点。精修在已接受的新姿态重新线性化，失败就保留首步。两者都受相对本拍起点的净位移限制。最终跟踪缩放和 FK 验收保持原位。

**为何不能直接去掉重试或缩步**

- **能否只试全步**　以归档关节姿态叠加标准差 0.35 rad 的独立正态扰动，裁到关节范围，筛取末端在工作区内、距最近面不超过 12 mm 的姿态。随机种子 409，位置扰动 0.1–50 mm 后裁入内区，转角 0.001–0.4 rad。2,000 个独立请求中 20 个用了缩步，最小 1/32。只试全步仍有解，但这 20 个关节目标均变化，最大差 3.07°。
- **重试有独立作用**　另取 1,200 个合成边界请求，3 个进入重试，2 个找回可接受解。可用默认关节范围依次取上、上、下、上、上、下、上，`previous=None`，周期 62.5 ms，位置 `[0.4135882, -0.0079819, 0.3494917]` m，WXYZ `[-0.1535852, 0.4757682, 0.1066748, 0.8594630]` 复算。去掉重试返回 `ik_no_progress`，保留时最大关节增量约 0.00205 rad。该极端构型仅用于离线数值测试。
- **分支改写对照**　原函数与内存改写在上面的 2,000 组近边界和 1,200 组极限请求、另 2,000 组归档姿态扰动和 553 帧的四种输入（原请求、原地、零时间预算、模拟跟踪滞后）上，关节解或拒绝原因逐项相同。具体构造的失败率不代表实验发生率。

<a id="damping"></a>

**Pink 阻尼的等价条件**　[ManiUniCon][mu-tasks] 使用 `PostureTask`。将参考设为**每次 QP 自身的起点**并用同一组权重时，Pink 的 `DampingTask` 可以表达对零增量的偏好。复测本机固定基座七轴、代价权重 0.1、553 个关节姿态，两种 `compute_qp_objective` 的二次矩阵与一次项最大差均为 0。保持参考不动而 J1 增加 0.1 rad 时，一次项相差 0.001。

[本地姿态任务](../dexmani_real/control/ik.py#L354-L369)还包含各关节权重、阻尼和上拍速度先验。直接换成阻尼任务会改变目标。先让速度偏好、臂形与约束分别接受对照，再评估关节路径、肘部位置、近奇异、贴边制动和滞后。末端误差小不能证明关节路径等价。

<a id="hand"></a>
### 9.2 手部重定向先换求解器，保留目标构造作对照

**复测口径**　`observations/vr_landmarks` 的 21×3 点经 `hand_shape` 得到掌系向量。本机右手 URDF、SDK 顺序、同一内缩限位。首个实测裁入内区作种子，后续用前一解热启动。VECTOR 使用比例 1、Huber 0.02、正则 0.008。DexPilot 使用比例 1、投影与退出均 30 mm、Huber 0.03、正则 0.004。各方案最多 300 次评估、25 ms。下表使用原库实现，未修改[梯度问题](#objective5)。

- 近捏指人手拇指到最近长指距离小于 30 mm。这 101 帧中离拇指最近的都是食指，次近指至少远 7.03 mm。比较机器人 FK 中**人手所选同一指对**的绝对间距误差。101 帧来自同一次连续录制。
- 末节夹角取[各指 FK 方向](../dexmani_real/geometry/kinematics.py#L88-L102)与对应人手方向的夹角，共 553×5 个数。小指贴上限指 SDK 下标 11 与内区上限相差小于 `10⁻⁵` rad。超步幅统计 552 次相邻更新中任一轴超过 0.25 rad 的次数。
- 各组 553 帧均返回 NLopt 状态 3。原始解未滤波、未限速，不能用超步幅次数推断设备越速，也不能把几何误差当作抓取成功率。

<a id="vector9"></a>
<a id="vector14"></a>

| 原始解与输入 | 近捏 / 全段间距 P95，mm | 末节夹角 P95，° | 小指贴上限，帧 | 超步幅，次 |
| --- | ---: | ---: | ---: | ---: |
| 当前自研 | 0.23 / 25.54 | 28.6 | 0 | 5 |
| VECTOR 五条人手腕尖向量 | 11.26 / 23.90 | 85.9 | 401 | 5 |
| VECTOR 九条人手向量 | 6.67 / 8.96 | 84.4 | 282 | 6 |
| DexPilot 十五条人手向量 | 17.09 / 22.05 | 85.2 | 379 | 33 |
| VECTOR 十四条，人手指尖和等长末节 | 9.03 / 9.46 | 62.5 | 3 | 4 |
| VECTOR 九条，本机合成指尖 | 6.63 / 18.95 | 30.7 | 0 | 8 |
| VECTOR 十四条，本机合成指尖和等长末节 | 7.69 / 19.91 | 28.8 | 0 | 7 |

**如何取舍**　九向量加入四条长指到拇指的向量，十四向量再加入五条按机器人长度构造的末节向量。[配置](#vector14-config)相同时，合成指尖可明显改善末节夹角，但在本段会增大全段间距误差。替换目标构造与替换求解器必须分开评估。当前算法显式拟合开度，近捏指标天然更有利于它。

**前次含滤波和限速的对照**　在内存中只替换 `_solve` 及它持有的优化器，以合成指尖为输入，十四向量另用等长末节。保留 [`propose_start`](../dexmani_real/teleop/retargeting/solver.py#L78-L85)、[动态边界、原滤波、限速与提交](../dexmani_real/teleop/retargeting/solver.py#L150-L200)。归档第一笔实测建立起点，此后用关键点来源时间、`control_ns` 和 `action_hand_sdk_reply_ns` 模拟每拍成功提交。三组各 552 次更新均为状态 3。含起点的 553 帧示教目标得到下表。关节差按每帧相对当前自研的最大绝对差统计。没有模拟实际计算延迟和设备跟随。

| 示教输出 | 近捏间距 P95，mm | 末节夹角 P95，° | 关节差 P95，rad |
| --- | ---: | ---: | ---: |
| 当前自研 | 1.63 | 29.1 | 0 |
| 只换九向量 | 7.57 | 32.2 | 0.545 |
| 只换十四向量 | 8.57 | 29.7 | 0.318 |

改以同一初始实测和首帧手形建立相对锚点，九、十四向量相对原接管目标的关节差 P95 分别为 0.653、0.399 rad。**建议先将十四向量作为保留指向的简化候选，九向量作为不含方向项的对照**　若以精细开度为主，当前实现仍是基线。先明确任务允许的开度和关节变化，再判断能否删掉自研求解器。重标定后单独验证是否还需要合成指尖。

**接管零点**　前次用本机绝对解下标 139 的近捏姿态、HOME 和 HOME 下标 3 改为 −0.02 rad 三个起点对照。保留本地合成指尖，16 Hz 等间隔模拟 100 次静止更新并提交，滤波与限速保持默认。十四向量使用 [`RelativeAnchor.alignment`](../dexmani_real/teleop/retargeting/landmarks.py#L57-L71) 及[变换后的方向](../dexmani_real/teleop/retargeting/landmarks.py#L168-L171)时，最大单关节漂移小于 6×10⁻⁸ rad。只将方向换回未经锚点对齐的人手掌系方向，第一次更新后最大偏移 0.0181 rad，100 次内达到 0.1571 rad。无论如何简化，零增量都要逐项对齐。

**移植前还需核对三处差异**

- **小指补偿**　单独执行 [LeFranX 的函数][lf-pinky]，小指 17–20 号点沿直线取 0、30、50、70 mm，结果为 0、53.14、47.58、87.30 mm。中段方向反转。上游配置只取腕和指尖，不能由这个中间量推断最终关节反转。
- **手势识别**　[DexRoam 的互斥手势][dr-gesture]用于[录制控制][dr-gesture-use]。默认指尖编号按 25 点，直接传 21 点会越界。即使换下标，布尔手势也不能作为连续对捏强度或多指接触真值。
- **候选状态**　前次对照发现[投影状态][dr-project]在构造目标函数时就改变。本机库设进入 30、退出 35 mm，冷启动给 32 mm 不投影。先给 29.5 mm，只构造目标函数，跳过优化和提交，再给 32 mm，仍投影。[SeqRetargeting.reset][dr-reset] 后复测相同，已初始化的[低通][dr-filter]也保留历史。只在启用滞回时才有这一宽度的记忆区间。按段重置投影和滤波，段内拒绝候选则恢复上次提交的标志，不能只还原关节。

<a id="hand-filter"></a>
### 9.3 滤波与限速分开评估

[腕姿](../dexmani_real/teleop/wrist.py#L28-L46) 的位置和旋转分别积分两套变截止频率公式。[手部](../dexmani_real/teleop/retargeting/solver.py#L129-L187) 还需两组关节历史、多次指尖 FK、逐指运动增益和捏合增益，末端再做 `tanh` 限速。先固定求解器单测滤波，避免两类改变同时发生。

- 首选 [ManiUniCon 一阶低通][mu-filter] 的递推。按实际来源间隔算 `α = 1 − exp(−2π f Δt)`。位置和关节用欧氏增量，旋转在最短旋转向量上乘增益后复合。腕包和关键点各用自己的时钟。断段重锚，重复帧不推进。只启用一层平滑。

**前次手部对照**　固定 553 个原始解、初值、62.5 ms 步长和逐指 `tanh` 限速，只改滤波。间距统计上述 101 帧，关节二阶差分取每拍各轴最大绝对值。这个指标只反映命令变化剧烈程度。

| 手部滤波 | 间距误差中位 / P95，mm | 关节二阶差分 P95，rad |
| --- | ---: | ---: |
| 当前自适应 | 0.434 / 1.501 | 0.0715 |
| 1 Hz 单层 | 0.615 / 8.224 | 0.0425 |
| 2 Hz 单层 | 0.284 / 3.196 | 0.0656 |
| 3 Hz 单层 | 0.159 / 1.913 | 0.0792 |

**关闭两个 boost 也无法复现参考低通**　对 2 Hz、62.5 ms 的单位阶跃，前次原始值和滤后值均为 0。[本地线性输入积分](../dexmani_real/teleop/retargeting/solver.py#L145-L148) 在两个 boost 都关闭时首步为 0.3073。[ManiUniCon][mu-filter] 与 [DexRoam][dr-filter] 均为 0.5441。给两者相同初值、按关键点接收间隔逐拍更新 `alpha`，用归档 553 个手目标重放，552 次更新最大差 4.45×10⁻¹⁶ rad 以内。两者都会立刻写入历史。若试算 1 后放弃，再输入 0，两者都返回 0.2481，保留上次提交的 0 则应返回 0。可直接用作离线对照。在线只需相同的递推算式，沿用 [`HandEstimate → commit`](../dexmani_real/teleop/retargeting/solver.py#L150-L200) 保存已提交历史，无需再包一层有状态滤波器。

**判断**　先对 2–3 Hz 做多任务离线复核，暂留逐指限速。1 Hz 虽更平滑，本段尾部误差更大。手指频率不直接用于腕姿。验证通过后再删除逐指增益及只为增益存在的 FK。[重定向限速](../dexmani_real/teleop/retargeting/solver.py#L179-L186)取上次 SDK 回包至本次求解开始的时长和单周期两者中较小者。[联合提交](../dexmani_real/devices/robot.py#L274-L309)另用前次臂发布和手写入起点核对实际最早提交时刻。两处时钟不同。

**前次腕部对照**　[两个 beta 都允许为零](../dexmani_real/configs/teleop.py#L39-L58)。位置和旋转增益此时都退化为上述 `α`。取同一录制的 553 个 `vr_wrist_recv_ts_ns`，相邻间隔 53.43–79.18 ms，使用原标定、前一归档臂目标的 FK 和原工作区，分别运行 `map_wrist` 与简化递推。在 1.25、2、3、4、5、6、7 Hz 下，位置差小于 2×10⁻¹⁶ m，角度差小于 5×10⁻¹⁶ rad。本段没有触发贴边裁剪。无需再加滤波器类、配置开关或一层外部平滑。

| 腕部参数 | 相对未滤波映射的位置 / 旋转残差 P95，mm / ° | 位置二阶差分范数 P95，mm | 合成 20 mm / 10° 阶跃到 90% 的更新次数 |
| --- | ---: | ---: | ---: |
| 默认自适应 | 1.61 / 4.39 | 8.96 | 1 / 4 |
| 固定 1.25 Hz | 17.44 / 5.66 | 4.86 | 5 / 5 |
| 固定 3 Hz | 5.22 / 2.26 | 7.47 | 2 / 2 |
| 固定 5 Hz | 2.15 / 0.91 | 8.89 | 2 / 2 |

腕部阶跃条件为 16 Hz、零初值、单轴输入。固定 5 Hz 的响应较快，前次交替输入 ±0.2 mm 和 ±0.2° 各 64 拍，末 8 拍最大幅值达 0.151 mm 和 0.151°，默认仅 0.048 mm 和 0.049°。固定频率会改变抖动与时延，切勿同时改腕姿、手形和 IK 后只按一次抓取判断。

<a id="keep"></a>
## 10. 保留项与后续验收

### 10.1 有反例支持的保留项

**前次插值对照**　用 [EgoSteer `SmoothJointInterpolator`][ego-otg]，设 7 轴、100 Hz、本机速度、加速度和 jerk 上限。HOME 静止起步，相对目标 `[0.12,0.02,0.02,0.02,0,0,0.03]` rad，第 50 步后反向。每步都确认时，120 步位置与本机 [`ArmTrajectory`](../dexmani_real/devices/arm/trajectory.py#L42-L64) 逐值一致。上游构造参数 `alpha` 分别给 0.1、0.9，结果仍相同，`update` 未用它。再从 HOME 只给 J1 增量 0.12 rad，首个候选未发送便重算。本机两次均为 3.49×10⁻⁵ rad，上游第二次为 2.79×10⁻⁴ rad，原因是上游每次都推进输入状态。离线可直接做对照，在线保留 [伺服成功再提交](../dexmani_real/devices/arm/controller.py#L293-L298) 及独立制动。

**基线复测轨迹极值**　在本机 Ruckig 0.17.3 上构造单轴运动。步长 0.01 s，初始位置、速度、加速度为 `(0, 1, 0)`，目标为 `(−1, 0, 0)`，速度、加速度、jerk 上限分别为 2、2、20，单位依次为 rad/s、rad/s²、rad/s³。调用一次 `update` 取完整轨迹。`position_extrema[0].max` 返回 0.096667 rad，`at_time(0.55)` 给出 0.299167 rad 且速度近零。给定区间 [−2, 0.27] rad，[本地极值复核](../dexmani_real/devices/arm/trajectory.py#L67-L93) 正确抛出 `PositionLimitError`。保留恒加速度段的速度零点检查、制动段检查和[发送后才推进参考](../dexmani_real/devices/arm/trajectory.py#L42-L64)。后续升级库仍应复测。

**前次导出与回放对照**　用 [R1 的写读链](#r1) 生成三拍，每组单独改变列出的条件。下表为本地实测的 Raw 回放候选区间和实际 Zarr 区间，各区间均左闭右开。未连接设备。

| 中间拍条件 | 训练 | 回放 |
| --- | --- | --- |
| 一次 CRC 错误后在期限内重试成功，其他证据齐全 | `[0,3)` | `[0,3)` |
| SDK 过流、手反馈关节掩码、控制时过流标志三者分别触发 | `[0,1) [2,3)` | `[0,1) [2,3)` |
| 臂首回执失败、手部部分提交、手确认恰好等于截止，各自独立测试 | `[0,1) [2,3)` | `[0,1) [2,3)` |
| 已确认的 `resend` | `[0,1) [2,3)` | `[0,3)` |
| DAgger 来源依次为专家、策略、专家 | `[0,1) [2,3)` | `[0,1) [1,2) [2,3)`，须选段 |

丢弃且提供部分提交故障时，临时任务目录只留下 `episode_001.submission-failures.json`。这支持保留故障记录与是否发布轮次的独立决策。CRC 一行描述历史数据审核。真机回放创建机器人时仍启用[严格 CRC](../dexmani_real/replay.py#L134-L147)。

**前次留出与去重对照**　在临时目录复制一份 Raw 到另一个会话，保留 `episode_id`。两份同时入选会触发[重复身份检查](../dexmani_real/dataprocess/export_zarr.py#L171-L178)。[`--exclude`](../dexmani_real/dataprocess/export_zarr.py#L294-L322) 只排指定来源名，另一份仍可入选。[`--holdout`](../dexmani_real/dataprocess/export_zarr.py#L349-L390) 同时排除两份，显式指定副本则报错且未发布。合并新示教与 5 拍 DAgger（策略、专家、专家、策略、专家），默认监督保留示教全段和纠正 `[1,3) [4,5)`。另构造第 3 拍失败，审核上界 3 仅保留 `[1,3)`，上界 4 被拒。两例 `expert_ratio` 分别为 0.6、0.4。精简导出器时保持身份、路径、行区间三种语义。

**回放的边界**　[起点 10°](../dexmani_real/replay.py#L35-L40) 检查操作者摆位，[逐步限速](../dexmani_real/replay.py#L93-L108) 检查文件内相邻目标，首拍仍需经过设备提交前实测检查。任何一项都不能覆盖另外两项。[离线 CLI](../scripts/replay_episode.py#L24-L28) 显式开启工作区提示，执行入口的 [Replay 构造](../dexmani_real/replay.py#L126-L131) 沿用 `review=False`。建议共用同一份离线摘要，标明工作区提示只核对离散末端样本。执行模式的实际行为以[操作说明](../README.md#标定与真机准备)和脚本参数为准。本评审没有执行轨迹。上述软件检查不提供碰撞检测。

<a id="order"></a>
### 10.2 实施顺序与验收标准

[问题索引](#rules)按影响排序。实施时先保留能解释行为的证据，再改处置规则。前四组可并行。第 3 组在改变告警筛选前先核对回执和封口。计划不限时异步运行时，提前验证第 5 组。

| 顺序 | 范围 | 通过条件 |
| ---: | --- | --- |
| 1 | 连续目标与恢复权限 · [R2](#r2)、[R18](#r18) | 同时记录上一目标、候选、反馈及各自时间。区分固定反馈、正常滞后和制动后首步。坏帧与求解拒绝可区分，能追溯保持前后的 V 请求、连接和恢复时点。新增限值或修改授权须另做真机验收 |
| 2 | 录制决定 · [R9](#r9) | 覆盖同批正反顺序、停机中按键、封口后按键、仅 trace、写盘失败和下一轮。逐项核对首次明确意图、停止或退出原因、实际文件，急停和故障上报仍可生效 |
| 3 | 告警与原始证据 · [R1](#r1)、[R14](#r14)、[R10](#r10)、[R6](#r6) | 首写及 CRC 重试的回包时间与返回码取自同一记录，迟到回包不改变提交未知状态。每路末序号不越过封口。对末拍告警、保持、插值端点、逐指缓存、漏断段和逆序回执逐行对照 Raw、回放段与监督行。筛选变更另存差异 |
| 4 | 复用手部点云检查点及跨数据集比较 · [R7](#r7) | 同一模板重打包应匹配，改坐标、点序、连杆或分段可检出。旧模板来源缺失时标明未知。跟踪配置按来源拆分，深度计数跨数据集比较时核对物理尺度 |
| 5 | 调度与预算 · [R4](#r4)、[R3](#r3)、[R13](#r13) | 区分任务未返回和请求未发起，已作废的预测不得用于交接。覆盖预算等号两侧、禁手及取消。相同时间原点下分别核对发布、手确认、首次伺服和实测，保留设备提交前复查 |
| 6 | 恢复计时与标定 · [R5](#r5)、[R19](#r19)、[R12](#r12) | 连续与间断越界有不同记录，纯臂短窗与启手停稳分测。手眼标定报告留一诊断覆盖与失败原因，VR 标定报告内点时间跨度。用独立真值核对，诊断不得覆盖正式外参 |
| 7 | 复现与等价配置 · [R11](#r11)、[R16](#r16) | 可从预测请求追溯实际历史行、补帧与控制者。开环仍按训练段取窗，等待拍不补动作。等价配置的输出逐数组一致，实际周期、几何或点数变化仍能检出 |
| 8 | 感知与手形实验 · [R15](#r15)、[R8](#r8)、[R17](#r17) | 固定原始输入和起点，每次改变一项。报告小物体覆盖、背景误留、开度、释放延迟和重锚误拒，分别比较候选与最终提交。求解器和滤波器替换沿用[算法对照](#algorithms) |

[已实施的职责合并](#implemented)列入后续回归检查。沿用 16 个脚本入口、CLI、配置和 `iter_action_windows`，比对 Raw 与 Zarr 的字段、单位及来源。仅在职责不清或出现反向依赖时调整模块位置。

<a id="open"></a>
### 10.3 尚缺的证据

| 待验证 | 需要的数据 | 影响的判断 |
| --- | --- | --- |
| 设备与操作时序 | 当前格式的实机 Raw、主机和设备时间线、SDK 返回、操作员按键、慢盘与在途任务 | 告警归属、可达频率、推理超时、手部恢复和时间交错的实际发生情况 |
| 关节和接管 | 多操作者、空载、握物、主动离合、坏帧、近奇异、边界与释放，含放弃样本 | 偏差阈值、短停稳窗、对捏竞争和自动重锚权限 |
| 数据与策略 | 真实检查点、同轮 trace 和原始流、模板来源、含失败和截断的多轮数据 | 预测历史重建、监督选择、处理参数和特征的兼容性 |
| 点云和标定 | 随录平面、遮挡和空桌标注、独立方向及空间真值、更多轴向姿态 | 背景误留、细小物体覆盖、标定实际误差 |
| 入口与安装 | 外部调用清单、干净安装环境及实际设备驱动 | 公开接口、模型与第三方依赖版本 |

<a id="history"></a>
## 11. 核验范围与增量记录

### 基线评审的事实核查

| 需要澄清的口径 | 核查后的处理 |
| --- | --- |
| 恢复等待只给了一个时间 | [R5](#r5) 补上首拍 `gap`、首拍 `fresh` 和腕部移动对照，区分第 11 拍与第 15 拍的拒绝条件 |
| 食指两处中立位限制被列为重复 | [分别移除](#r8)均改变命令，改为共用意图、保留两处作用 |
| 保存意图与最终文件状态可能混淆 | [R9](#r9) 限定在首次录制决定前，已发布文件不受该决定影响 |
| 首步“确认”泛指执行成功 | [R13](#r13) 统一时间原点，区分父进程确认、首次伺服和实测 |
| 按收包总跨度判断标定覆盖充分 | [R12](#r12) 增加总跨度 9 s、内点跨度 0 s 的反例 |
| 1.054 与 1.056 mm 看来是同一统计量 | [IK](#ik) 按 552 次更新比较，单列计入锚定帧的结果 |
| 两套上游配置、不同 Policy 工作区结果混在一起 | [参考实现](#references)按版本和函数归类，[模型对照](#model-input)只依据固定提交 |
| 离线反例被当成现场发生率 | 逐项标出构造输入、受控交错、旧归档和未验证的真机条件 |

**固定基线**

- Real `aa7fb21290128121e68b3358dfec339555526a03`。Python 文件按 Git 清单解析和编译，主包 113 个，其中 94 个实现文件已逐项核对[迁移表](#mapping)，另有 19 个 `__init__.py`。`scripts` 16 个入口，随仓第三方代码 13 个 Python 文件。第三方仅核对接口和相关调用。
- 相邻 Policy `ca4d5808a1d58fdb6d61bc6d00bec1e5a5b9e25f` 使用提交快照。HTS `56483cc3b1283d599d8eaa944cebc88b06e16f33`。四个参考项目固定版本与源码链接见[复用表](#references)。
- `real_robot` 环境中 Pinocchio 2.7.0、Pink 4.2.0、DAQP 0.8.7、NLopt 2.7.1、dex-retargeting 0.4.6、Ruckig 0.17.3、NumPy 1.26.4、OpenCV 4.9.0.80。使用[旧录制](#sample)的对照需要同一份本地数据。

**基线复测**　重跑前次 1 组全仓检查和 49 组离线专项检查，输出与前次一致。另独立复核提交步长和期限、长时间等待、按键决定、封口、手模板与跟踪设置、标定内点、重定向、IK 和轨迹极值。对照代码为临时脚本和进程内变体，未作为仓内自动化测试提交。上述数量不代表独立缺陷数、覆盖率或真机通过率。

**限制**　没有连接 xArm、XHand、VR 或相机，没有运行四个上游系统、完整训练、实机跟踪、实体抓取或硬件故障注入。未做干净安装验证。参考项目适配、算法效果及所有阈值仍需按场景验证。

<a id="implemented"></a>
### 工作区等价精简记录

此前的等价精简以 Real `aa7fb21` 为基线，落实第 7 节中的等价改写和第 9.1 节的 IK 控制流拆分。第 6 节的整批目录迁移仍是备选方案。脚本、CLI、配置、[开环窗口 API](../dexmani_real/dataprocess/action_windows.py)、Raw 和 Zarr 格式沿用原约定。

| 机制 | 当前维护位置 | 需要保留的区别 |
| --- | --- | --- |
| VR 配对、连续性和候选目标 | [VRFollower](../dexmani_real/teleop/follow.py) 合并原跟踪器和接管中的跟随逻辑。[VRTeleoperator.commit](../dexmani_real/teleop/teleoperator.py) 同步更新腕、臂、手参考 | 示教可按原租期重发，专家拒解后重新锚定。设备停稳由 [VRRecovery](../dexmani_real/teleop/recovery.py) 独立判断 |
| 预测和提交 | [调度器](../dexmani_real/deploy/scheduler.py) 确认请求身份和预测时效，[Episode](../dexmani_real/runtime/episode.py) 统一开拍、断段和提交截止 | 手部动态预算在解码和设备提交前分别核实。制动允许在拍间发出 |
| 设备证据 | [设备命令](../dexmani_real/devices/commands.py) 统一连续目标起点和臂回执列。[HandSafety](../dexmani_real/devices/authority.py) 确定故障优先级和恢复时刻下界。[手部停稳](../dexmani_real/devices/hand/standstill.py) 保存首次确认时间 | 父进程和设备进程都要检查故障。实测、提交和设备确认各自计时 |
| 录制和训练 | [录制器](../dexmani_real/runtime/record.py) 等待写盘，[EpisodeFiles](../dexmani_real/storage/episode_manager.py) 处置产物，[RawReader](../dexmani_real/storage/hdf5_reader.py) 审核回执，[导出器](../dexmani_real/dataprocess/export_zarr.py) 筛选监督来源 | 已确认的重发可回放。训练还要核对控制者、前缀和观测，DAgger 纯观测导出仍筛专家 |
| 特征与几何 | [RobotFeatures](../dexmani_real/perception/features.py) 维护动作语义、读取需求和相机时钟。[策略布局](../dexmani_real/perception/policy_layout.py) 供开环和部署共用 | 录制附加图像不改变模型输入。HOI 回补帧不能成为直接观测锚点 |
| 共享入口 | [标量校验](../dexmani_real/utils/validation.py)、[点动](../dexmani_real/runtime/jog.py)、[独立回放](../dexmani_real/replay.py)、[部署结果与逐拍追溯](../dexmani_real/deploy/results.py) | 脚本和公开导入路径保持稳定。策略结果摘要和可选逐拍明细保持独立 |

**进一步合并的边界**

- 对照 [EgoSteer 切换控制权][ego-switch]，[示教与接管](../dexmani_real/teleop/follow.py)共用 VR 连接代次检查、目标提交和缺口判定。控制权切换、拒解后重锚和成功计数由各流程决定。模型输入连续缺失时，原因变化不会延长等待期限。
- [XHandProcess](../dexmani_real/devices/hand/process.py) 根据反馈时间、在途读取、发送间隔和收发预算判断能否连续跟随及按时提交。保留解码前和设备提交前的复查，两次之间设备状态可能变化。
- 对照 [ManiUniCon 的累计终点][mu-ends]，[RawReader.selected_ranges](../dexmani_real/storage/hdf5_reader.py) 为回放和导出统一生成 Raw 左闭右开区间，遇到未选行、控制者或代次变化就断段。Zarr 的累计终点仍按导出行计算。对照 [LeFranX 的重录清理][lf-save]和 [DexRoam 的录制结束处理][dr-record]，保留停采、等待写盘、发布或丢弃的顺序。
- [相机采集](../dexmani_real/devices/camera.py) 从共享通道读取所需字段。[点云处理](../dexmani_real/perception/pointcloud.py) 只接收深度射线，在线特征和预览分别复用各自的投影器。

<a id="tracking-and-control"></a>
**跟踪来源和控制阶段**

- [HOITrackingTask](../dexmani_real/perception/hoi.py#L80-L106) 统一任务目录、对象顺序、提示词、跟踪配置、资源检查和模型构造。[部署预检](../dexmani_real/deploy/preflight.py)核对输入后检查资源，[在线进程](../dexmani_real/deploy/vision.py)独立创建模型。[离线标注](../dexmani_real/dataprocess/annotation.py)仅在确实需要重算时检查资源、创建跟踪器。模板校验不加载跟踪后端。
- 对照 [ManiUniCon 的时间索引][mu-align]和 [DexRoam 的长度插值][dr-time]，本仓保持相机原生时钟。计算时间差时使用有符号整数纳秒，避免混合有符号和无符号时间导致边界精度丢失。短时保持仍要核对同段、原始来源和有效期。
- 对照 [EgoSteer 的控制权核验][ego-queue]，[VRFollower](../dexmani_real/teleop/follow.py#L51-L74) 统一核对当前连接和包所属连接。按 V 绑定新连接后仍须等待新包。[Episode.target_expired](../dexmani_real/runtime/episode.py#L145-L150) 负责目标过期停机。[PolicyRollout](../dexmani_real/deploy/rollout.py) 分别用 `_set_phase` 记录阶段变化、`_finish_window` 收回预测并决定是否保持。拍末租期不足时保留本拍已记录的跳过原因。
- 参照 [LeFranX 的逐设备清理][lf-close]复核会话退出。模型等待、录制封口、设备停稳仍有各自的失败证据和顺序约束，见[关闭流程](#wait-and-close)。

**手部反馈与录制**

- 对照 [DexRoam 的关节重排][dr-map]和 [ManiUniCon 的历史读取][mu-read]，关节按 SDK 编号归位，偏置按通道名取用。单次 [XHandState](../dexmani_real/devices/hand/feedback.py#L64-L85) 只更新对应通道的有效手指。[HandController](../dexmani_real/devices/hand/controller.py) 持有跨帧缓存，复校前清除触觉值和来源时间，关节读数保持原样。反馈期限统一用 [HandConfig.feedback_max_age_ns](../dexmani_real/configs/xhand.py#L127-L133) 换算，保持命令另有更短的时限。
- 对照 [LeFranX 的错误处理][lf-crc]和 [EgoSteer 的参考快照][ego-capture-hand]，本仓保留复位回执、上次通过验证的偏置和当前应用状态。[校准记录](../dexmani_real/devices/hand/xhand.py#L165-L178)只在连接或校准回执中传输。复位前因接触被拒时旧偏置仍可生效，发起复位后失败则停用，回执丢失记为未知。部署和 Raw 读回共用[两个标志](../dexmani_real/devices/hand/feedback.py#L48-L51)。
- 对照 [DexRoam 的录制结束流程][dr-record]，[EpisodeRecorder](../dexmani_real/runtime/record.py) 从本轮连接的手部进程取得告警流和校准快照，写线程就绪后挂接保持记录，封口时解除。首拍前的保持和事件都记在行号 `-1`。异步告警仍按告警时刻归入控制拍。[封口竞态](#r10)与[写回执竞态](#r14)另列。

**离线验证。** 在 `real_robot` 环境运行 `python -B -m pytest -q -p no:cacheprovider`，本仓 58 项测试通过，覆盖[控制](../tests/test_control.py)、[手部反馈](../tests/test_hand_feedback.py)、[时序](../tests/test_timing.py)、[录制](../tests/test_recording.py)、[回放与导出](../tests/test_raw.py)和[相机与 HOI](../tests/test_perception.py)。以下是额外的一次性基线对照，未把本地录制或相邻仓库作为单元测试依赖。

- 553 帧归档观测的腕姿请求、臂手目标、锚定和拒绝结果一致，含 19 次模拟拒解重发。旧录制只作为观测输入。
- 2,200 组模拟示教与接管分支、18,000 个模拟调度拍、10 万组双槽回执判定一致。模拟绕过实际 SDK 和物理运动。
- 三种来源、两组监督、两组字段共 12 组当前格式 Raw 导出。9 组产物一致，3 组均拒绝错误的监督来源。在 Policy `ca4d580` 和 `1b6e240` 快照中分别读回 22 个动作窗口。
- 与本轮合并前对照，6,000 组 Raw 选行与分段、60 组视觉配置结果一致。模拟 RGB 和 RGB-D 相机写入，并用 `spawn` 子进程验证父子双方可见同一组故障时间。
- 660 组模拟跟踪序列共 13,892 帧，单、双、四物体在启用或关闭回补时的位姿、有效性与来源记录均和合并前一致。用临时 Raw 对照离线标注、复用、重读、部署预检及在线点云发布。跟踪器与资源检查使用模拟实现。另测大于 2⁵³ ns 的来源时间和保持期限相差 1 ns 的边界。
- 改动前后各模拟 1,600 次手部读取，均发布 1,499 帧，逐字段内容一致。6 组连接和复校结果经进程管道和临时 Raw 写回，校准状态、命令、控制拍和事件一致，含错序回执。
- 对这 6 组状态分别导出合力、分布力和双通道，各测纯观测与带动作监督，共 36 组 Zarr。纯观测保留 6 拍，动作监督剔除重发和未确认提交后保留 4 拍。产物与改动前逐文件一致，触觉值逐项匹配在线共用的 `align` 输出。
- 16 个脚本的 `--help` 和 3 个入口的 `--print-config` 在归一化仓库路径后与基线一致。

**来源与异常数据复核**

- 用替身隔离 FK 和手模板加载，枚举 12,287 种非空且两类点云互斥的字段组合。清理前后的读取需求、对齐时钟和处理参数一致。对各组合中的观测字段逐个改变关节、触觉、时钟或帧率，716,320 次校验的接纳与拒绝结果一致。另用真实 FK 模型检查末端与指尖的关节依赖。
- [RawReader](../dexmani_real/storage/hdf5_reader.py) 在按列读取前区分 HDF5 分组与采样数组。仅导深度和 RGB-D 都在选帧前核对完整深度流。混合目录中分别构造错误的深度流、相机记录、控制命令及缺失的相机配置，均只拒收异常轮次。重读 Zarr 后，另一轮的四帧 RGB 和深度与预期一致。显式指定异常轮次时导出失败，未发布目标目录。
- [观测校验](../dexmani_real/perception/policy_layout.py#L68-L120) 先检查模型字段的来源和对齐规则，再比较检查点与实际参数。在两个 Policy 快照上将两侧 `joint_state.alignment` 同时替换为字符串，关节和末端动作的开环窗口均拒绝读取。有效数据的筛选和格式保持不变。

另在临时目录构建并安装 wheel，对安装包复跑同一套测试，核对设备进程模块、点动、回放、部署入口及模型、手模板和标定文件。单独导入 `iter_action_windows` 未加载在线部署或视觉后端。Ruff 检查与格式检查通过。默认 mypy 检查源码和脚本仍有 47 处依赖导入问题。合并 HOI 后端入口前为 52 处，重复导入位置减少并不等于依赖已补全。用 `MYPYPATH` 指向相邻 Policy 源码并用 `--follow-imports=silent` 只列出本仓诊断时，源码、脚本和测试有 43 处第三方库或类型声明导入问题，含新增测试读回 Zarr 时的类型声明缺失。仅在额外使用 `--ignore-missing-imports` 时 134 个文件全部通过。

**另行处理。** [R1–R19](#rules) 全部开放，包括 R14 的 SDK 记录读取和 R18 的恢复权限。未改变安全阈值、控制频率、训练标签规则或算法。第 9 节的求解器替换、二级目标消融、滤波与限速实验单独评估。未连接设备，未运行完整训练、策略推理或实机视觉后端。

### 后续只维护这一份评审

此前各轮同一问题的多次复现已合并到对应编号。原始编号保持稳定，索引和正文按优先级及职责排列。调整优先级时同步更新索引、正文顺序与验收表。源码变化后先记录新旧提交及工作区差异，再沿受影响的调用方、数据格式和消费者复核。更新对应条目的结论、反例、验收和状态。没有相关变化时沿用原证据，不累计新的“通过轮次”。

| 日期 | Real / Policy | 覆盖和状态 |
| --- | --- | --- |
| 2026-12-23 | `aa7fb21` / 多个历史版本 | 历史评审从 R1–R8 扩展到 R19。目录、类和算法建议均未实施 |
| 2026-12-23 | `aa7fb21` / `ca4d580` | 合并重复结论，校正上表口径，增加独立反例。R1–R19 仍开放，只更新本文件 |
| 2026-12-23 | 基于 `aa7fb21` 的工作区 / `ca4d580`、`1b6e240` | [等价精简与离线对照](#implemented)，R1–R19 状态不变 |
| 2026-12-23 | 基于 `aa7fb21` 的工作区 | 复核 19 项的相关源码，重排[优先级](#rules)与[验收顺序](#order)。仅更新本文件，未重跑历史专项实验，未新增真机证据 |

[dr-bound]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L54-L60
[dr-config]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/retargeting_config.py#L208-L233
[dr-decision]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/gestures/capture_state_machine.py#L142-L170
[dr-dpgrad]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L540-L575
[dr-filter]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer_utils.py#L1-L17
[dr-gesture-use]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/gestures/capture_state_machine.py#L118-L168
[dr-gesture]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/gestures/recognizer.py#L27-L73
[dr-gradient]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L270-L304
[dr-horiz]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/geometry.py#L26-L33
[dr-indices]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L357-L371
[dr-join]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/storage/async_writer.py#L423-L462
[dr-layout]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/constants.py#L105-L122
[dr-license]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/LICENSE#L1-L5
[dr-lowpass]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/retargeting_config.py#L232-L235
[dr-map]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/hands.py#L36-L56
[dr-mean]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L203-L239
[dr-next]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/pipeline.py#L196-L216
[dr-opt-lic]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/LICENSE#L1-L5
[dr-optim]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L90-L102
[dr-overrides]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/retargeting_config.py#L155-L165
[dr-project]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/optimizer.py#L462-L505
[dr-record]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/storage/episode_manager.py#L95-L168
[dr-ref]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/hands.py#L85-L108
[dr-reset]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/seq_retarget.py#L154-L161
[dr-schema]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/storage/schema.py#L22-L35
[dr-send]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/hands.py#L111-L143
[dr-seq]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/seq_retarget.py#L112-L134
[dr-seqlim]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/third_party/dex-retargeting/src/dex_retargeting/seq_retarget.py#L22-L34
[dr-time]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/dexroam_alignment/resampling.py#L210-L234
[dr-yaml]: https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml#L1-L12
[ego-batch]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/geometry.py#L16-L45
[ego-bootstrap]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L954-L978
[ego-capture-arm]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/arm/arm/arm_ik_node.py#L291-L314
[ego-capture-hand]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/hand/hand/hand_ik_node.py#L384-L393
[ego-delta]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/hand/hand/hand_ik_node.py#L440-L458
[ego-license]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/LICENSE#L1-L4
[ego-otg]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/hand/hand/Ruckig_Interpolator.py#L43-L78
[ego-pedal]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L654-L670
[ego-pop]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L1186-L1211
[ego-queue]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L1109-L1146
[ego-snapshot]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L905-L930
[ego-switch]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L557-L580
[ego-trans]: https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/geometry.py#L69-L79
[lf-builder]: https://github.com/wengmister/vr-dex-retargeting/blob/664abe2a77eebdad56641c69a9313d8102b63b10/src/dex_retargeting/retargeting_config.py#L207-L234
[lf-cap]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/robots/utils.py#L84-L119
[lf-close]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/scripts/dual_robot/dual_vr_record.py#L355-L379
[lf-config]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/xhand_vr/config_xhand_vr.py#L7-L19
[lf-crc]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/robots/xhand/xhand.py#L299-L326
[lf-index]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/xhand_vr/xhand_vr_teleoperator.py#L257-L292
[lf-license]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/LICENSE#L2-L5
[lf-map]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/xhand_vr/vr_hand_detector_adapter.py#L400-L435
[lf-pair]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/robots/franka_fer_xhand/franka_fer_xhand.py#L213-L248
[lf-pinky]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/xhand_vr/vr_hand_detector_adapter.py#L27-L84
[lf-processing-loss]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/xhand_vr/xhand_vr_teleoperator.py#L196-L210
[lf-save]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/scripts/dual_robot/dual_vr_record.py#L307-L336
[lf-solver]: https://github.com/wengmister/vr-dex-retargeting/blob/664abe2a77eebdad56641c69a9313d8102b63b10/src/dex_retargeting/optimizer.py#L333-L346
[lf-submodule]: https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/.gitmodules#L1-L3
[lf-yaml]: https://github.com/wengmister/vr-dex-retargeting/blob/664abe2a77eebdad56641c69a9313d8102b63b10/src/dex_retargeting/configs/teleop/xhand_right_dexpilot.yml#L1-L20
[mu-align]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/timestamp_accumulator.py#L32-L46
[mu-bounds-real]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/pcd_utils.py#L781-L803
[mu-depth]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/pcd_utils.py#L1147-L1169
[mu-ends]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/tools/zarr2lerobot/convert_zarr_to_lerobot.py#L155-L164
[mu-filter]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/filter.py#L7-L14
[mu-ik]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/ik_solver.py#L176-L217
[mu-license]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/LICENSE#L1-L5
[mu-marker]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/tools/calibration/simple_calib_via_aruco_marker.py#L156-L193
[mu-read]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/shared_memory/shared_memory_ring_buffer.py#L201-L235
[mu-rgbd]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/pcd_utils.py#L1256-L1277
[mu-schedule]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/customize/act_wrapper/chunk_wrapper.py#L44-L70
[mu-tasks]: https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/ik_solver.py#L103-L141
