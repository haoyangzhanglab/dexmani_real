# 06　通信协议与接口速查

[全景图](README.md) · [策略与接管](05-policy.md) · 下一篇 [参考项目对照](07-comparison.md)

[设备](#外部输入与设备调用) · [共享内存](#进程间的连续数据流) · [控制通道](#控制请求与回执) · [提交时序](#联合提交时序) · [延迟拆解](#怎样拆解一次提交的延迟) · [故障排查](#部分提交与停机) · [跨仓接口](#跨仓数据接口)

排查一次下发要分清三个边界。设备 SDK 接收的是关节指令或数据请求，进程之间交换的是共享样本、邮箱目标和带截止时间的操作，数据集保存的是可供事后验收的记录。下文列出项目实际读写的字段，厂商设备协议止于 SDK 接口。

## 外部输入与设备调用

| 连接 | 接收或读取 | 发送或交付 | 失败与时效 |
| --- | --- | --- | --- |
| [VR](../../dexmani_real/teleop/stream.py) | `tcp_server` 默认监听 8000，也可选 `tcp_client`、`udp` | 头显姿态供朝向标定，右腕和 21 点供控制 | 解码、解析与传输超时跳过本次读取，由上层检查数据是否过期 |
| [RealSense](../../dexmani_real/cameras/realsense.py) | `pyrealsense2`，按需 RGB 或 RGB-D | 启动时的 [CameraSnapshot](../../dexmani_real/geometry/camera.py) 和逐帧载荷 | 未配置序列号时要求只发现一台相机，启用通道连续 2 s 无新帧报错 |
| [xArm7](../../dexmani_real/robots/xarm7/xarm7.py) | `XArmAPI` 按 IP 连接，`get_err_warn_code` 与 `get_joint_states` 取控制器状态和关节 | Mode 1 下 `set_servo_angle_j`，角度用 rad | SDK 返回码与控制器错误分别检查。STOP 调用 `set_state(4)` 后再取状态核对 |
| [XHand](../../dexmani_real/robots/xhand/xhand.py) | `XHandControl`，默认串口 RS485、3000000 波特，也支持 EtherCAT。`read_state` 取状态 | `send_command` 写 12 关节，`reset_sensor` 逐指复位 | 串口回包耗时达到 100 ms 即超时，位置提交另有更短的预算。CRC、过流和触觉板错误分开处理 |

**VR 报文。** 本机对照 `hand-tracking-sdk@56483cc` 的 `src/hand_tracking_sdk/parser.py`、`models.py` 与 `convert.py`。HTS 按 UTF-8 行解析，标签与载荷以冒号分隔，数值由逗号分隔。下面仅示意格式，第三行省略中间点。

```text
Right wrist: 0.20,0.30,0.40,0,0,0,1
Head pose: 0,1.60,0,0,0,0,1
Right landmarks: x0,y0,z0,...,x20,y20,z20
```

姿态输入为 `x,y,z,qx,qy,qz,qw`，关键点须含 63 个数。位置从 Unity 的 $(x,y,z)$ 映射到 FLU 的 $(z,-x,y)$，姿态经基变换后转 WXYZ。标定额外施加水平朝向旋转。控制使用接收器的 `last_recv_ts_ns`，包内调试时间不替代它。无效的新腕姿或点集会清掉对应的可配对值，避免与旧缓存拼出伪新样本。

**关节顺序。** 臂为 `joint1` 至 `joint7`。XHand 从拇指到小指依次为 3、3、2、2、2 个自由度。手部状态按 SDK 的关节 ID 重排，缺失、重复、越界均不能作为正常反馈。FK 通过关节名映射到 URDF。完整列表见 [ARM_HAND_JOINT_NAMES](../../dexmani_real/kinematics/robot_model.py)，Raw 的 `meta` 同时记录关节名。

## 进程间的连续数据流

[SharedMemoryRingBuffer](../../dexmani_real/utils/shared_memory.py) 用固定 NumPy dtype、共享数组和最新序号实现单写多读，源码限定 Linux x86_64。公共头为 `sequence:int64` 和 `available_ns:int64`。序号从 1 递增，0 表示尚无样本。写方先填载荷和头，再更新最新序号。各流独立计数，不能跨流比较序号大小。

| 写方 → 读方 | 主要载荷，形状为单条样本 | 时间含义 |
| --- | --- | --- |
| 臂 → 控制与录制 | `qpos`、`qvel` 均为 `float64[7]`，rad 与 rad/s | `timestamp_ns` 取查询起点 |
| 手 → 控制与录制 | `qpos:float64[12]`、`current_ma:int16[12]`、板卡状态、过流掩码 | `timestamp_ns` 为读起点，`reply_ns` 为回包 |
| 手 → 触觉录制 | 可选 `tactile_aggregate:int16[5,3]`、`tactile_dense:int16[5,120,3]` | 各自配 `uint64[5]` 逐指时间 |
| 手 → 告警流 | `operation`、`request_id`、`sdk_code`、`joint_mask:bool[12]` | 独立事件，不能用控制拍数推算次数 |
| VR → 人工控制与录制 | `wrist_pos:float64[3]`、`wrist_quat_wxyz:float64[4]`、`landmarks:float64[21,3]` | 腕和点各有接收时间及序号，`recv_ts_ns` 取较早值 |
| 相机 → 特征、跟踪与录制 | `rgb:uint8[H,W,3]`，可选 `depth:uint16[Hd,Wd]`，各自帧号 | 按通道记录首次接收时间，帧组取较早值 |
| HOI → 控制与录制 | `object_pointcloud:float32[1024,3]`、`request_sequence`、`sequence_id` | `sequence_id` 指向相机帧组，`timestamp_ns` 沿用该帧组 |
| 臂 → 控制与回执归档 | `command_id`、首次取走与伺服起止时间、`servo_ok` | 只跟踪某目标首次发送的证据，后续伺服点不逐个归档 |

臂手反馈环各 64 槽，VR 320 槽，过流告警 256 槽，相机按 `max(18, 2 × fps + 4)` 分配。读取 `[start,stop)` 时，复制前后都检查 `latest - start < capacity - 1`，给正在写但未发布的一槽留余量。被覆盖抛 `BufferError`，不会悄悄替换成最新样本。字段定义见[传感通道](../../dexmani_real/observations/streams.py)、[臂协议](../../dexmani_real/robots/xarm7/protocol.py)和[手反馈](../../dexmani_real/robots/xhand/feedback.py)。

## 控制请求与回执

| 方向与通道 | 内容 | 接收条件 |
| --- | --- | --- |
| 父 → 臂，双向管道 | `ArmRequest(deadline_ns, home)`，可选 `HomeSegment` | 流式准备或预检后的 HOME 段。父进程等待结果，回执未收回时关闭该连接避免串包 |
| 父 → 臂，单槽邮箱 | `command_id`、`taken_ns`、`expires_ns`、`q_goal:float64[7]`、`hold` | 联合位置目标发布前检查上一目标首次伺服成功。制动允许立即覆盖。邮箱锁不跨 SDK 调用 |
| 父 → 手，双向管道 | `(request_id, operation, deadline_ns, feedback_ns, target)` | 单个在途请求。操作包括 `connect`、`calibrate`、`stream`、`home`、`hold`、`stream_hold` |
| 手 → 父，管道与共享写记录 | `(request_id, result, error)` 和 `SDKWrite(started_ns, return_code, reply_ns)` | 位置确认须匹配请求号、SDK 写入区间和返回码。`reply_ns` 最后写入，0 表示尚无回包证据 |
| 父 → HOI，请求环 | `active`、`after_ns`、`after_sequence` | 只处理请求后且两路时间合格的帧，读取端再核对请求序号 |
| 父与设备，共享信号 | `stop_signal`、`emergency_signal`、手部故障状态，另有各进程关闭信号 | 取消、急停、关闭与保持有不同语义。父进程另以 `cancel_epoch` 防止旧操作重入 |

`ArmRequest` 的响应由[臂进程](../../dexmani_real/robots/xarm7/process.py)处理。手部写入细节见 [HandChannels](../../dexmani_real/robots/xhand/protocol.py) 和 [XHandProcess](../../dexmani_real/robots/xhand/process.py)。父进程向手发送位置请求前先清空旧写入起止时间。确认时要求回复的请求号匹配，管道结果等于 SDK 返回码，且 $t_{\rm request}\le t_{\rm write}\le t_{\rm reply}\le t_{\rm confirm}$。取消时仍在原截止时间内回收响应，避免把迟到回包配给下一次请求。

## 联合提交时序

```mermaid
sequenceDiagram
    participant T as 控制线程
    participant A as 臂进程
    participant H as 手进程
    participant L as 命令记录
    T->>T: 复查控制权和预算
    alt 发布前预算不足
        T->>T: 跳过本拍
    else 进入提交
        T->>L: 先登记尝试与原始请求
        T->>T: 复核目标、反馈与时间
        T->>A: 发布邮箱目标
        par 臂异步处理
            A->>A: 取目标、生成参考、准入
            A-->>L: 首次伺服回执或取走证据
        and 手写入与父进程确认
            T->>H: stream 和 request_id
            H->>H: 记录 SDK 写入与回包
            H-->>T: 管道回复或超时
            alt 手确认及时且复核通过
                T->>L: stage = complete
                T->>T: 更新动作参考
            else 部分提交或结果未知
                T->>L: 记录已发布项和未知项
                T->>T: 触发停止
            end
        end
    end
    L->>L: 按命令号合并臂证据
```

图中两条并行支路表示臂取走和手写入的相对先后不固定。**父进程可以先完成联合提交，臂的首次伺服结果随后才到达。** 臂回执经结果环由录制器归集。`send_action` 回来时的 `complete` 允许更新控制参考，下一次联合位置发布仍受前一臂回执约束。录制关闭时没有 Raw 写线程。

[提交入口](../../dexmani_real/robots/xarm7_xhand.py) 在起步和制动后按实测检查首步，连续步相对最近一次完整联合目标检查。周期 $P$ 以秒计，各轴须满足 $|\Delta q_i|\le v_i P+10^{-9}$ rad。连续步的等待量按臂、手分别向上取整到纳秒，并以一拍为上限。下式的时间均为 ns。

$$
d_G=\min\left(P_{\rm ns},\left\lceil 10^9\max_{i\in G}\frac{|\Delta q_i|}{v_i}\right\rceil\right),
\qquad t_{\min}=\max(t_{\rm arm,pub}+d_A,\ t_{\rm hand,start}+d_H).
$$

两项的基准分别取上次臂发布时间和手部 SDK 写入起点。手指重定向另用上次 SDK **回复**时间保守地生成候选步长。手进程相邻写起点还受 83 Hz 上限约束。臂发布前要考虑旧目标过期时刻、求解和复核所用反馈的有效期。

**什么时候即使来得及发布臂目标，也要跳过本拍？** 手的读写共用一个设备进程。`read_due_ns` 在读取期间记为读起点加预算，读完清零。若读取已超出预算且尚未返回，`submission_fits` 直接拒绝。否则从当前时间、`read_due_ns` 和 `next_send_ns` 中取最晚值，再加 `hand.submission_budget_s`（默认 15 ms），结果须严格早于 `submit_by_ns`。例如截止为 162.5 ms，最早可写时刻为 147.5 ms 时，已经不能发布。

## 从控制拍查到设备

以一条人工抓取目标为例。沿用[对齐算例](03-perception.md#同一控制拍的四种对齐)的相对时间，单位 ms。假设本拍计划在 100 ms 开始，周期 62.5 ms，`submit_by_ns` 对应 162.5 ms。VR 两路中较早一路在 90 ms 收到，目标最长有效 250 ms，因此 `arm_expires_ns` 对应 340 ms。

| 相对时间或顺序 | 位置 | 可以得出的结论 |
| --- | --- | --- |
| 100 | 第 48 行 `ticks.cutoff_ns`，臂冻结序号 188 | 训练观测最多看到臂样本 188 |
| 冻结后 | `ticks.control_arm_sequence=188` | 求解使用臂反馈 188，字段仅存序号，无法推出精确读取时刻 |
| 130、132 | 臂样本 189 查询、发布 | 可供本次提交复核，不能回填旧观测 |
| 134 | 命令 44 的 `attempt_ns` | 登记尝试。随后复核用 `arm_feedback_sequence=189`，该字段不记录复核时刻 |
| 135 | `arm_published_ns` | 臂目标对设备进程可见 |
| 136、142、143 | `sdk_started_ns`、`sdk_reply_ns`、`hand_confirmed_ns` | 手写入、SDK 回包和父进程确认分开记录 |
| 144、145、148 | `arm_taken_ns`、`servo_started_ns`、`servo_returned_ns` | 若 `servo_ok` 为真，首次臂伺服成功。实测到位另查反馈 |

设请求号有效、SDK 返回 0，且 `stage=complete`。手部确认在 143 ms 完成，早于 162.5 ms。首次伺服在 145 ms 开始，早于 340 ms。若只把 `servo_ok` 改为假，[回执验收](../../dexmani_real/datasets/raw/command_log.py)返回 `arm_unconfirmed`。若仅把 `hand_confirmed_ns` 推迟到 162.5 ms，恰好碰到截止时刻也会得到 `hand_unconfirmed`。

### 怎样拆解一次提交的延迟

仅对时间戳存在且顺序有效的记录做差。Raw 中为 0 的回执时间戳表示尚无证据，应先排除，不能拿来当计时起点。

| 想量什么 | 两端字段，后者减前者 | 本例 |
| --- | --- | ---: |
| 冻结后到尝试提交，含求解、检查和可能的等待 | `cutoff_ns` → `attempt_ns` | 34 ms |
| 邮箱发布到设备进程首次取走 | `arm_published_ns` → `arm_taken_ns` | 9 ms |
| 臂首次伺服调用 | `servo_started_ns` → `servo_returned_ns` | 3 ms |
| 手 SDK 写入 | `sdk_started_ns` → `sdk_reply_ns` | 6 ms |
| 手 SDK 回包后到父进程确认 | `sdk_reply_ns` → `hand_confirmed_ns` | 1 ms |
| 手确认时距联合提交截止还有多久 | `hand_confirmed_ns` → `submit_by_ns` | 19.5 ms |

两条设备路径在时间上重叠。两份成功证据对应的较晚时刻为 148 ms，距冻结 48 ms。这个差值无法给出物理到位时间，也不能据此推算纯模型耗时。臂复核反馈虽只有 5 ms 的样本年龄，原求解反馈已达 45 ms，二者都按 135 ms 的发布时间验收。手反馈按首次取用的 94 ms 计算，确认时年龄为 49 ms。

查表时用 `commands.tick` 连接控制行，`command_id` 连接臂回执，`hand_request_id` 连接手请求。`ticks.slot` 是相对轮首的计划拍号。`request_slot` 和 `action_index` 只描述策略预测来源。`ticks.phase` 记录 `EXPERT`、`POLICY` 或 `HOLD`，`commands.source` 记录 `teleop`、`expert`、`policy` 或 `hold`。

[ActionRequest](../../dexmani_real/actions.py) 保留进入控制链的请求。人工分支存过滤后的腕部 XYZ 和 WXYZ，共 7 维，建锚时另记 `hand_mapping`。策略分支存本拍选中的 19 或 21 维向量。Raw `request` 预留 21 个 `float64`，按 `request_size` 取有效前缀。未提供的目标位置用 NaN，缺少的 SDK 码和策略索引用 −1。训练标签来自 `arm_target`、`hand_target`，见[数据验收](04-data.md#怎样认定一条有效动作)。

## 部分提交与停机

**先选证据来源。** [命令表](../../dexmani_real/datasets/raw/command_log.py)记录每次尝试，包含成功、预算不足和出错的行。某次尝试有异常时再查[故障摘要](../../dexmani_real/robots/commands.py)，两者按 `command_id` 或 `hand_request_id` 关联。进程内的停稳标志要在运行时检查。

| 去哪里查 | 能查到什么 |
| --- | --- |
| `data.h5/control/commands` | `kind`、`stage`、目标、`arm_published_ns`、`servo_ok`、`sdk_started_ns`、`sdk_reply_ns`、`sdk_code`、`hand_confirmed_ns` 等扁平字段 |
| `episode.json` 的 `submission_failures[]` | `arm_publication_unknown`、`hand_write`、`hand_error_reply`、`hand_submission_unknown` 等诊断信息。独立手保持失败没有臂字段。未发布时见[旁路文件和部署报告](04-data.md#一轮记录如何落盘) |
| [臂进程共享信号](../../dexmani_real/robots/xarm7/protocol.py) | `sdk_stop_handled`、`stop_error`、`stop_observed_ns`。Raw 没有这些列，事后可查停机错误阶段、日志和实测反馈 |

| 看到的证据 | 如何解释和继续排查 |
| --- | --- |
| `insufficient_budget` | 可在发布前返回空结果，不推进参考或游标。查看是否已有尝试行及 `arm_published_ns` |
| `arm_publication_unknown=true` | 在 `arm_publication` 阶段发生 `KeyboardInterrupt` 等非 `Exception` 中断且尚未记下发布时间。可能已解锁邮箱，不能推断没有发布 |
| 有 `arm_published_ns`，没有成功的 `servo_ok` | 检查取走、准入、返回与过期时间。锁忙可能只留下首次取走记录，后续进入 SDK 才补结果 |
| `hand_submission_unknown=true` | 首先须缺少父进程确认。在此前提下，有 SDK 写入证据，或已分配请求号却未收到同号错误回包，都会判为未知。同号错误回包无法排除已经进入 SDK 的写入。禁止据此重复下发 |
| 手部确认迟到 | `stream` 会先记真实确认时间再检查截止，`hand_submission_unknown=false` 仍可能失败。`hold` 和 `stream_hold` 须在时限和故障检查都通过后才记确认 |
| XHand 过流 | 读写汇总码 1501035 或关节板码 110 可触发记录。仅在告警窗口内且未停止时只告警，其他阶段锁存并请求停止 |
| xArm STOP 已返回 | 核对 SDK 状态、`sdk_stop_handled`、`stop_error` 与连续反馈形成的 `stop_observed_ns`。停止状态和物理停稳分别确认 |

**保持与停机。** 轮内首次进入保持时发臂制动和独立的 `stream_hold`，后者受控制取消约束。继续保持时按需续发臂制动。普通停机先通知臂停止，仍允许执行 `hold`。若已有有效的手保持确认，可复用它，此后只要 `stream` 或 `home` 开始 SDK 写入就作废旧确认。因此收尾没有新增手命令时，应再查摘要的 `hand_hold`。

新保持由[手进程](../../dexmani_real/robots/xhand/xhand.py)取上次 SDK 写入结束后的实测位置，检查能否覆盖提交预算，必要时重新读，再将目标裁到额定关节限位。手部已锁存故障或急停时不再发新的保持指令，手部处理异常也要继续核对臂停止。停稳证据因运动或断流失效时不能继续沿用。软件保护不能替代硬件急停。

## 跨仓数据接口

| 生产者 → 消费者 | 关键内容 | 对照位置 |
| --- | --- | --- |
| 录制 → 回放及导出 | `data.h5` 的 `meta`、`streams`、`control`，`episode.json`，可选 RGB 视频与 HOI 标注 | [Raw 布局](04-data.md#一轮记录如何落盘) |
| 导出 → 策略训练 | `data/<field>`、`meta/episode_ends`、来源范围、`dt` 与 `data_processing` | [训练行溯源](04-data.md#从训练行追溯到命令) |
| 检查点 → Real | `PolicyInfo` 的模态、频率、布局与处理定义 | [准入检查](05-policy.md#检查点是部署入口) |
| Real → `predict` → Real | 输入按历史堆叠，RGB 为 `uint8[T,H,W,3]`，关节为 `float32[T,19]`，点云为 `float32[T,N,C]`。RTC 可带 `rtc_prefix[L,D]`、`delay_steps`、`rtc_guidance_cap`。输出 `float32[F,D]` | [窗口算例](05-policy.md#预测窗口算例) |

这里的 `predict` 是本机 Python 调用。没有为该链路定义 ROS 消息、网络模型服务或 LeRobot 数据集适配协议。
