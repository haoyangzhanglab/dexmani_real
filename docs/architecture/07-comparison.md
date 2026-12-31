# 07　四个参考项目与 DexMani Real 的机制对照

[全景图](README.md) · [协议与接口](06-protocols.md)

四个项目分别帮助解释接口与数据组织、设备并发、人工接管和触觉闭环。本文以 `dexmani_real@fa7e326b` 为本地基线，外部项目按 2026-12-31 查阅的官方文档、源码和数据卡对照。GitHub 源码链接固定到下表版本，项目网页与数据卡后续可能更新。这里只比较具体机制，不据此推断兼容性、实测性能或安全等级。

## 先看证据

| 参考项目 | 本地证据 | 关系 |
| --- | --- | --- |
| LeRobot [`bba596a4`](https://github.com/huggingface/lerobot/tree/bba596a450a12705ae1641bd7e42354af137d54f) | [动作窗口调度器](../../dexmani_real/policies/action_chunking.py) 的模块说明、[代码规范](../../code_style.md#4-配置与实验复现) | 明确参考 ActionQueue 思路，以及用元数据表达字段与轮次边界的方法 |
| ManiUniCon [`85c6f2e3`](https://github.com/Universal-Control/ManiUniCon/tree/85c6f2e32ecf9f2bed62d202b058c39623444686) | [SharedMemoryRingBuffer](../../dexmani_real/utils/shared_memory.py) 的类说明 | 明确标注缓冲实现改自 ManiUniCon |
| EgoSteer [`5af0c63f`](https://github.com/egosteer/robot-stack/tree/5af0c63f313db576612b94eb8010cf4cc73c7321) | [控制权切换](../../dexmani_real/experiments/rollout/episode.py)、[相对抓握](../../dexmani_real/teleop/retargeting/xhand.py) | 相对运动接管的机制对照，未见直接复用声明 |
| T-Rex [`ba4047ce`](https://github.com/ZhuoyangLiu2005/T-Rex/tree/ba4047ce3e9f3d2013d60de600e136897e90ccb8) | [触觉采样](../../dexmani_real/robots/xhand/feedback.py)、[策略输入白名单](../../dexmani_real/policies/deployment.py) | 采集与策略用法的能力对照，未见直接复用声明 |

## LeRobot　动作与数据集的接口

[Robot](https://github.com/huggingface/lerobot/blob/bba596a450a12705ae1641bd7e42354af137d54f/src/lerobot/robots/robot.py#L215-L239) 和 [Teleoperator](https://github.com/huggingface/lerobot/blob/bba596a450a12705ae1641bd7e42354af137d54f/src/lerobot/teleoperators/teleoperator.py#L202-L209) 通过特征描述、观测和动作方法定义设备边界。`Robot.send_action` 的接口约定返回经驱动调整后实际发送的指令，例如限速后的角度。DexMani Real 保留原始请求、受约束目标、设备回执与反馈，训练前还要把首个臂伺服成功和手部 SDK 写入确认关联回同一目标。

| 同一个问题 | LeRobot | DexMani Real |
| --- | --- | --- |
| 怎样分隔不同轮次 | [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 用元数据定位跨轮共享的 Parquet 与 MP4 片段 | Raw 按轮保留多频率数据，训练 Zarr 用累计 `episode_ends` 和 `episode_id + raw_range` 反查 |
| 怎样在推理时继续执行 | [ActionQueue](https://github.com/huggingface/lerobot/blob/bba596a450a12705ae1641bd7e42354af137d54f/src/lerobot/policies/rtc/action_queue.py#L53-L73) 区分用于条件生成和用于执行的动作，并处理延迟与队列合并 | 单个在途请求、只读历史快照与控制线程独占游标，按提交结果更新 |
| 怎样衔接重叠预测 | [RTC](https://huggingface.co/docs/lerobot/en/rtc) 在新动作块生成时使用上个动作块的重叠前缀 | Real 提供剩余物理动作与计划延迟，由 `dexmani_policy` 执行条件预测，交接时跳过已提交的前缀 |

**推理期间发生接管。** LeRobot 的 [merge](https://github.com/huggingface/lerobot/blob/bba596a450a12705ae1641bd7e42354af137d54f/src/lerobot/policies/rtc/action_queue.py#L236-L275) 在带快照时检查队列代次，旧快照与当前代次不同就拒绝合并。DexMani 的 [resolve](../../dexmani_real/policies/action_chunking.py) 直接检查请求对象是否仍为 `pending`，即使旧预测的拍号看起来可用也会丢弃。对照时可以在接管前保留一个在途请求，检查其返回后是否改变了当前可执行动作。

**数据互读。** 两份数据集即便都含 `action` 和轮次元数据，仍需确认动作代表请求、提交还是实测，确认观测相对动作的时间位置。当前输出格式为 `dexmani.real.canonical`，没有声明可由 LeRobotDataset 直接加载。

## ManiUniCon　设备并发与共享内存

[ManiUniCon 的启动入口](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/main.py#L29-L48) 用共享存储组织传感器、控制和策略组件。[SharedStorage](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/shared_memory/shared_storage.py#L19-L114) 定义机器人状态与动作，支持关节和笛卡尔控制模式。[原始环形缓冲](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/shared_memory/shared_memory_ring_buffer.py#L43-L55) 按读取预算、最大历史长度与预期写入频率分配空间，写得太快时可以等待或报错。

DexMani Real 的[进程拓扑](README.md#运行时拓扑)保留多个独立数据源，对写入和动作交付做了不同处理。

- **连续样本**按固定 dtype 写共享环。读方按序号复制，前后核对覆盖。若写盘跟不上，读者会看到 `BufferError`，写方不会等待慢读者。
- **关节目标**经臂邮箱和手请求通道提交。流式伺服可以多次使用同一目标，训练验收仍需首次发送的回执。
- **停止与取消**有独立事件和状态，不依赖某个传感流继续发布。

**写者赶上读者时。** ManiUniCon 的缓冲容量为最大回读条数加上写入速率、复制时间预算和安全系数乘积的向上取整值。[写入函数](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/utils/shared_memory/shared_memory_ring_buffer.py#L125-L154) 检查旧槽保留时间。DexMani 的读方在复制前后查序号差。例如 64 槽环最新序号为 164 时，起点 102 仍能读到，101 已触发 `BufferError`。遇到录制积压先找哪路环被覆盖，遇到命令未确认再查[邮箱与管道](06-protocols.md#联合提交时序)。

## EgoSteer　人工接管的锚点和数据边界

[EgoSteer Robot Stack](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/README.md#L158-L173) 在 ROS 2 环境中共用遥操作、模型执行和人工纠正流程。策略运行在独立模型服务，操作员通过脚踏切换控制，接管后将人的相对变化叠加到机器人当前姿态。[模型接口配置](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/config/model_interface.yaml#L1-L29) 分开给出控制频率、执行长度、动作模式和人工干预开关。

| 维度 | EgoSteer 公开实现或数据 | DexMani Real |
| --- | --- | --- |
| 组织方式 | 双臂 RealMan，跟踪器和手套输入，机器人节点与模型服务分离 | 单臂 xArm7 与 XHand 右手，HTS 输入，本机模型线程和独立设备进程 |
| 接管起点 | 以接管瞬间人的相对变化驱动当前机器人姿态 | 先保持并判稳，用同一份实测建立腕部和五指抓握锚点，首个目标完整提交才切换 |
| 频率和发布格式 | [RealWorld 数据卡](https://huggingface.co/datasets/EgoSteer/EgoSteer-RealWorld) 记录臂链 100 Hz、手链 80 Hz、相机 30 Hz，发布数据重采样到 30 Hz，状态和动作各 74 维，LeRobot v3 | 默认为示教 16 Hz、臂伺服 100 Hz、臂反馈 25 Hz、手反馈 30 Hz。按控制拍重建 Zarr，动作为 19 或 21 维 |
| 人工纠正 | 运行栈允许执行中人工接管和交还 | `HOLD` 隔离前后预测，`human` 导出只接纳每轮一个连续专家段 |

**接管时刻。** EgoSteer 的[示例配置](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/config/model_interface.yaml#L2-L28)把 `control_frequency` 设为 30、`action_execution_len` 设为 8，`human_in_the_loop` 默认为关闭。比较接管实验时要确认实际启用了纠正流程。DexMani 可直接对照[按键行 34、保持行 35 与专家首行 41](05-policy.md#接管时控制表怎样变化)。公开 RealWorld 数据卡描述的是示教数据，不能据此推断其人工纠正数据沿用 DexMani 的监督规则。

## T-Rex　触觉采集与触觉闭环

[T-Rex 硬件栈](https://github.com/ZhuoyangLiu2005/T-Rex/blob/ba4047ce3e9f3d2013d60de600e136897e90ccb8/hardware_code/README.md#L1-L16) 使用双臂 Vega-1 与两只 Sharpa Wave，采集手套、跟踪器、多相机和指尖触觉数据。其控制栈说明了全臂 IK、自碰撞与环境碰撞处理。DexMani Real 当前的常规流式路径检查关节和末端工作区，桌面几何检查限于[手动 HOME](02-control.md#安全检查覆盖范围)。

[T-Rex 项目说明](https://tactile-reactive-dexterous.github.io/)和[推理客户端协议](https://github.com/ZhuoyangLiu2005/T-Rex/blob/ba4047ce3e9f3d2013d60de600e136897e90ccb8/hardware_code/eval/README.md#L8-L30)区分慢速视觉动作规划与快速触觉修正。典型排期是每 16 个机器人步发起慢请求，在块内第 0、4、8、12 步用新触觉细化，复用慢分支的缓存。同一服务端为有状态的 ZMQ REP，快请求仍可能等待慢请求。

| 维度 | T-Rex | DexMani Real |
| --- | --- | --- |
| 动作参考系 | [客户端](https://github.com/ZhuoyangLiu2005/T-Rex/blob/ba4047ce3e9f3d2013d60de600e136897e90ccb8/hardware_code/eval/eval_trex_async.py#L1112-L1130) 使用相对块起点的局部末端增量，每臂 XYZ + 6D 旋转，另加每手 22 个绝对关节目标 | `action_ee` 为基座系绝对末端 XYZ + 6D 旋转，加右手 12 个绝对关节目标 |
| 触觉数据 | 指尖力与形变进入快速推理路径 | 逐指合力 N、局部分布力计数、配对触点基座坐标，用于记录、导出与分析 |
| 动作块内的新信息 | 新触觉能改变后续预测 | 现有策略使用声明的视觉与本体观测。RTC 输入补充的是前一预测的剩余动作 |
| 高频执行 | 模型在慢规划之间执行触觉细化 | 100 Hz Ruckig 根据既有目标生成伺服参考，触觉未接入该控制律 |

**同样的 9 个末端分量，解码为什么不同。** T-Rex 和 DexMani 都用[旋转矩阵的前两列](https://github.com/ZhuoyangLiu2005/T-Rex/blob/ba4047ce3e9f3d2013d60de600e136897e90ccb8/hardware_code/eval/eval_trex_async.py#L283-L297)。设动作块起点为 $(p_0,R_0)$，T-Rex 客户端把局部增量还原为 $p=p_0+R_0\Delta p$、$R=R_0\Delta R$。DexMani 的 [solve_action_ee](../../dexmani_real/actions.py) 直接读取基座系绝对目标。若起点绕 Z 转过 90°，局部 +X 的 1 cm 增量对应基座 +Y 的 1 cm 位移。直接把这三个增量写作 DexMani 的 XYZ 会丢掉起点与旋转。

比较接触任务时，应分开报告传感器更新频率、策略重新计算频率和设备伺服频率。判断模型能否因滑动而改变抓握，要沿着触觉样本一直查到预测输入和动作更新。

## 对照实验的核对顺序

1. 从[动作字段](04-data.md#如何生成-zarr)确认单位、关节顺序、绝对量或增量、坐标系与标签证据。
2. 从[时间对齐](03-perception.md#选样规则)确认观测当拍可见、参考时间、监督段及窗口边界。
3. 从[调度算例](05-policy.md#预测窗口算例)核对推理延迟、实际执行下标和切段后的第一步。
4. 从[运行记录](01-runtime.md#取消异常与追溯)区分启用的传感器、真正进入模型的字段和实际生效的运动保护。
