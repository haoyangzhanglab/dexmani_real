# DexMani Real 项目全景图

[项目首页](../../README.md) · [真机实验指南](../../scripts/README.md) · [系统架构](#系统架构) · [进程拓扑](#运行时拓扑) · [学习闭环](#从示教到下一轮训练) · [模块索引](#模块索引) · [脚本索引](01-runtime.md#实验入口)

DexMani Real 让人和策略控制同一套 xArm7 与 XHand 右手，并把每轮操作转成可追溯的学习样本。读代码时可以沿两条线走。**控制线**回答谁有权发出下一个目标、设备接受了什么。**数据线**回答决策时看到了什么、哪些目标能作为训练标签。两条线在每个控制拍的观测快照和命令记录处相交。

**跟一条动作走完整个项目。** 在 `pnp_apple_banana` 的合成示例中，策略执行时人接过控制权，纠正抓握后交还。两轮录制导出 104 行。为什么 RGB 和点云训练集第 87 行动作完全相同，第一关节的观测却相差 0.01 rad？

| 追踪顺序 | 在哪一层找答案 |
| --- | --- |
| ① 判定控制者 | [按键落在第 34 行，专家首个动作落在第 41 行](05-policy.md#接管时控制表怎样变化) |
| ② 找到对应 Raw 行 | [全局行 87 → 第二轮 → 轮内偏移 7 → 控制行 48](04-data.md#从训练行追溯到命令) |
| ③ 复原观测 | [四种预设怎样选帧、插值和复用触觉，为什么 HOI 回到帧组 134](03-perception.md#同一控制拍的四种对齐) |
| ④ 复核动作 | [命令 44 如何关联手确认与臂首次伺服回执](06-protocols.md#从控制拍查到设备) |
| ⑤ 复算标签 | [用自己的 Zarr 和 Raw 只读核对一行](04-data.md#用自己的文件核对一行) |
| ⑥ 验证处理一致性 | [将 24 拍的在线输入逐项对照同模态的离线窗口](03-perception.md#如何复核在线和离线的一致性) |
| ⑦ 找到训练窗口 | [同一条第 87 行动作，为何对应窗口 75 或 87](04-data.md#从全局行到训练窗口) |

**阅读基线**　`dexmani_real@fa7e326b`，跨仓接口对照 `dexmani_policy@8d52284` 和 `hand-tracking-sdk@56483cc`。频率与阈值来自该版本的默认配置或常量。图使用 Mermaid，公式使用 LaTeX。

**算例范围**　示例的按键、控制拍、传感器样本和设备回执由离线构造。Raw 读取、回放预检、训练导出和观测对照使用项目代码。文中时差用于复算，不能当作现场延迟、停止距离或成功率的测量结果。

## 从问题进入代码

| 想查什么 | 从哪里读 |
| --- | --- |
| 按 B 后谁启动采集，按 S 后谁收尾 | [01 运行架构与实验入口](01-runtime.md) |
| 捏合如何跟随，接管怎样保持已有抓握，何时限制动作 | [02 遥操作与运动控制](02-control.md) |
| 同一拍为何能导出不同关节状态，触点如何落在基座系 | [03 感知、标定与对齐](03-perception.md) |
| 哪一行可以训练，怎样从 Zarr 找回原始回执 | [04 数据、回放与训练](04-data.md) |
| 推理慢了一拍会执行哪步，接管后旧预测去了哪里 | [05 策略部署与人工接管](05-policy.md) |
| 数据经什么通道传送，超时时怎样判断是否已下发 | [06 协议与接口速查](06-protocols.md) |
| 哪些机制借鉴了其他项目，哪些能力有差异 | [07 四个参考项目对照](07-comparison.md) |

## 系统架构

图中从上往下读一个控制拍。实线表示数据和动作，虚线表示调度。示教、策略部署和人工接管共享 `ExperimentSession` 和 `Trial`。回放从 Raw 取目标，走独立的 `ReplaySession`。底部的实测反馈会进入后续控制拍。

```mermaid
flowchart TB
    CLI["脚本与配置"] --> S["会话与单轮调度"]
    VR["VR 右腕与关键点"] --> T["腕指重定向"]
    F["臂手反馈"] --> T
    S -.-> T
    S -.-> P["策略动作窗口"]
    F --> O["对齐与特征提取"]
    CAM["相机与物体跟踪"] --> O
    O --> P
    T --> E["末端位姿与手关节"]
    P --> K["按动作表示解码"]
    R["Raw 回放"] --> K
    K -->|action_ee| E
    E -->|微分 IK| J["臂手关节目标"]
    K -->|action| J
    J --> C["约束复核与联合提交"]
    C --> A["xArm7 伺服"]
    C --> H["XHand 写入"]
    A --> Z["回执与实测反馈"]
    H --> Z
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef device fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class VR,F,CAM,R,Z data
    class CLI,S,T,O,P,K,E,J,C control
    class A,H device
```

`Trial` 决定何时行动。遥操作和策略产生候选目标，`XArm7XHand` 负责复核与提交。沿着一拍的输入和输出，可以把现场常说的“动作”拆成四件事。

| 问题 | 关键记录 | 示例 |
| --- | --- | --- |
| 人或模型请求了什么 | `request[:request_size]` | 过滤后的腕姿，或模型选中的 19 维关节动作、21 维末端动作 |
| 最终提交了什么 | `arm_target`、`hand_target` 与提交阶段 | 7 个臂关节角和 12 个手关节角，单位 rad |
| 哪些目标有设备回执 | `command_id`、`servo_ok`、`hand_request_id` 及各阶段时间 | 首次臂伺服成功且手写入已确认，是生成训练标签的必要条件 |
| 机器人实际到了哪里 | `streams/arm`、`streams/hand` | 取实测关节及其时间，按需计算末端与指尖位置 |

**一条命令可以已发布到臂邮箱，手部写入结果却仍未知。** 即使软件记录 `stage=complete`，训练前还需检查首次臂伺服回执等证据。详见[联合提交时序](06-protocols.md#联合提交时序)。

## 运行时拓扑

下图合并展示示教和策略会话。上方橙色节点是独立子进程，蓝色节点是父进程内的线程，绿色节点表示通信通道或文件。相机、VR、物体跟踪和各后台线程按需启用。只有对应设备进程持有臂或手的 SDK 连接。

```mermaid
flowchart TB
    subgraph Workers["独立子进程"]
        V["VR"]
        C["RealSense"] -->|读帧环| X["物体跟踪"]
        A["xArm7"]
        H["XHand"]
    end
    V --> B["各流共享内存环"]
    C --> B
    X --> B
    A --> B
    H --> B
    L["键盘监听"] -->|按键事件| M["控制主线程"]
    M <--> P["模型推理"]
    M <--> G["场景点云"]
    M --> Y["示教提示音"]
    M -->|控制拍与命令| W["单轮写盘"]
    B -->|观测与回执| M
    B -->|各路原始流| W
    M --> D["命令与停止信号"]
    L -.->|停止| D
    W --> E["Raw 单轮目录"]
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef device fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class B,E,D data
    class M,P,G,W,L,Y control
    class V,C,X,A,H device
    style Workers fill:#faf8f4,stroke:#b6a690,color:#51452d
```

各路共享缓冲均为单写多读。主线程通过臂邮箱、设备管道与跟踪请求环把控制命令送回相应子进程。虚线表示键盘监听可以直接请求停止。某拍的模型输入可从历史样本构建，动作提交还要读新反馈。把两种读取合并，会丢掉复现实验所需的时间信息。[运行时钟](01-runtime.md#运行时钟)和[协议速查](06-protocols.md)分别说明何时读、如何读。

## 从示教到下一轮训练

```mermaid
flowchart TB
    D["VR 示教"] --> R["Raw · 原始流、拍与命令"]
    R --> Q["连续性与监督验收"]
    R --> V["查看与回放预检"]
    Q -->|重建观测与动作| Z["Zarr · 每个入选拍一行"]
    Q -->|拒收或跳过| L["导出报告"]
    Z --> B["dexmani_policy<br/>按轮切窗与训练"]
    B --> CK["检查点与处理定义"]
    CK --> M["部署预检与策略执行"]
    M -->|DAgger| H["保持、人工纠正、交还"]
    H -->|录制整轮| R
    M -->|自主录制| R
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef review fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class R,Z,CK data
    class D,B,M,H control
    class Q,V,L review
```

以抓起苹果为例。示教时操作者的腕姿先变成末端请求，IK 和限速决定最终关节目标。训练 RGB 策略时，导出器按彩色帧时钟重建动作前观测。换成场景点云时，同一控制拍会重新选 RGB-D 帧并插值关节。两种导出都从同一批合格关节目标生成动作。若部署时人工接管调整抓握，下一次 `human` 导出只选合格的连续专家段。训练由独立仓库显式启动。

## 沿调用链定位问题

| 现象 | 先查什么 | 下一步沿源码追踪 |
| --- | --- | --- |
| 相机已经启用，Raw 却没有图像 | [模型需求和录制模式](01-runtime.md#同名参数在什么阶段生效) | [camera_mode](../../dexmani_real/experiments/sensors.py) → [record_settings](../../dexmani_real/experiments/session.py) → [EpisodeRecorder.start](../../dexmani_real/datasets/raw/recorder.py) |
| VR 有包，腕指没有跟随 | 看 `skip_reason`，区分配对、保持和目标过期 | [run_expert_tick](../../dexmani_real/experiments/rollout/expert.py) → [VRTeleoperator](../../dexmani_real/teleop/tracking.py) → [手指重定向](02-control.md#手指重定向) |
| 上一拍动作正常，本拍没有新目标 | 比较计划拍、请求拍、预测下标及截止时间 | [select_action](../../dexmani_real/experiments/rollout/policy.py) → [select_ready](../../dexmani_real/policies/action_chunking.py) → [调度算例](05-policy.md#预测窗口算例) |
| 记录显示提交过，却缺少训练标签 | 先看提交阶段，再看臂首次回执、手确认和控制反馈 | [send_action](../../dexmani_real/robots/xarm7_xhand.py) → [rejection_reasons](../../dexmani_real/datasets/raw/command_log.py) → [training_rows](../../dexmani_real/datasets/training/quality.py) |
| 回放能选片段，导出却拒收 | 读 `export_report.json` 的 `reason`、`device`、`tick`，检查未选中的策略段 | [replay_ranges](../../dexmani_real/datasets/raw/reader.py) → [回放与训练验收对照](04-data.md#同一轮为什么有三个回放段和一个训练段) |
| 已收到停止响应，仍无法确认停稳 | 核对控制器状态、反馈新鲜度与稳定窗口 | [臂协议](../../dexmani_real/robots/xarm7/protocol.py) → [实测停稳](02-control.md#从停止请求到实测停稳) → [异常与清理](06-protocols.md#部分提交与停机) |

## 模块索引

| 模块 | 持有的状态或主要职责 | 下游 |
| --- | --- | --- |
| [configs](../../dexmani_real/configs/) | 设备与实验预设、校验、模式默认值 | 各入口的 `RealConfig` |
| [ui](../../dexmani_real/ui/) | CLI、键盘、图像窗口、提示音 | 会话与工具脚本 |
| [experiments](../../dexmani_real/experiments/) | 会话、单轮、控制权、录制决策、点动与回放 | 调度算法和设备 |
| [teleop](../../dexmani_real/teleop/) | VR 解析、稳定性、腕部与手指映射状态 | 专家动作 |
| [kinematics](../../dexmani_real/kinematics/) | 关节顺序、模型限位、FK、微分 IK、HOME 几何 | 动作解码、观测与回位 |
| [robots](../../dexmani_real/robots/) | 控制授权、设备进程、运动约束、提交记录和停稳 | 反馈流与回执 |
| [calibration](../../dexmani_real/calibration/) | VR 朝向、手眼外参、桌面拟合与加载 | 坐标变换、去桌面与 HOME |
| [cameras](../../dexmani_real/cameras/) | RealSense 通道、帧号、接收时间 | 相机帧与标定快照 |
| [geometry](../../dexmani_real/geometry/) | 位姿、投影、深度、滤波与采样 | 标定、观测及模板 |
| [object_tracking](../../dexmani_real/object_tracking/) | 任务资产、跟踪请求和物体点云 | 在线 HOI 与离线标注 |
| [observations](../../dexmani_real/observations/) | 字段依赖、快照、选样、对齐与特征 | 在线推理和离线导出 |
| [policies](../../dexmani_real/policies/) | 模型加载、观测历史、预测窗口与动作解码 | 策略控制拍 |
| [datasets](../../dexmani_real/datasets/) | Raw 读写、命令验收、训练段选择与 Zarr 发布 | 查看、回放和训练 |
| [utils](../../dexmani_real/utils/) | 多进程生命周期、共享内存、计时与原子文件写入 | 设备、实验和数据层 |
| [actions.py](../../dexmani_real/actions.py) | 动作语义、请求快照、标签编码、末端求解 | 录制、导出、部署与回放 |
| [paths.py](../../dexmani_real/paths.py) | 项目根目录及资源路径 | [模型、音频和模板](../../assets/) |

外部依赖分三层。[项目依赖](../../pyproject.toml)按控制、重定向、标定、几何和查看等用途拆分。物体跟踪依赖[单独的感知环境与资产](../../third_party/cordvip_geometry/README.md)。训练和加载真机检查点需要 `dexmani_policy`，文中跨仓文件名均相对各自仓库根目录。

> **真机边界**　`--print-config` 只检查静态配置。`--record none` 仍会控制真机。手动 HOME 的桌面检查只覆盖特定路径，不能据此推断常规运动会避障。操作前请阅读[采集前检查](../../scripts/README.md#采集前)，确认活动空间与硬件急停。
