# DexMani Real

用右手示教一次抓取，怎样得到一条能训练策略、也能追溯到真机的样本？

DexMani Real 控制 xArm7 和右手 XHand，接收 VR 手势，采集 RealSense 图像和设备反馈。每轮录制保存为 **Raw**，其中符合条件的连续片段写入 **Zarr**。用 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练后，可以把检查点带回真机做闭环实验，并在策略运行时接管、补充纠正示范。

```mermaid
flowchart LR
    V[VR 示教] --> R[Raw 录制]
    R --> A[审核与回放]
    R -->|筛选、对齐、分段| Z[Zarr 训练集]
    Z -->|训练| C[策略检查点]
    C --> P[真机运行]
    P -->|人工接管并录制| R
```

一次录制可以产生多个训练片段。比如一轮有 6 个控制拍，其中 1 拍重发了上次的目标，另有 1 次控制中断。若其他条件都满足，回放可以保留这次重发，训练只收 5 条新动作。[六拍示例](docs/training_data.md#六拍示例)给出了每一行的去向。

## 在没有机器人的电脑上开始

在仓库根目录使用 Python 3.10 或更高版本。下列命令只安装本项目、读取配置，不需要设备、录制文件或模型权重。

```bash
python -m pip install -e .
python scripts/collect_teleop.py pick --print-config
python scripts/export_zarr.py --fields joint_state action --print-config
python scripts/run_policy.py --num-episodes 1 --print-config
```

先对照三份输出。示教会话的任务名应为 `pick`，导出字段是 `joint_state` 和 `action`，策略运行预算是 1 轮。`--print-config` 只展示当前入口涉及的参数，不能验证设备连接或检查点兼容性。

## 按实验进度阅读

| 手头有什么 | 下一步 | 完成后可以检查什么 |
| --- | --- | --- |
| 一套新工位 | [01　配置设备与标定坐标系](docs/setup.md) | 哪些标定随相机、桌面或 VR 朝向改变 |
| 能稳定接收的 VR 数据 | [02　采集一次抓取](docs/teleoperation.md) | 示教如何开始、暂停、重新对齐和保存 |
| 一个 `episode_*` 目录 | [03　审核录制与选择回放区间](docs/episodes.md) | 哪些目标有完整回执，哪些区间能连续回放 |
| 一批原始录制 | [04　从控制拍构建训练样本](docs/training_data.md) | 观测与动作如何配对，训练行对应哪次录制 |
| 一个策略检查点 | [05　运行策略与采集人工纠正](docs/rollout.md) | 动作窗口如何交接，哪些纠正可以进入下一版训练集 |
| 需要手和物体几何的任务 | [06　准备模板与跟踪物体](docs/hoi.md) | 每个物体点来自哪个模板、哪帧图像和哪次位姿估计 |

各章以抓取任务 `pick` 为例。命令中的录制目录、标定与检查点都应替换为本次实验的实际路径。无需物体位姿的实验可以跳过第 06 章。

真机采集还要安装 [Hand Tracking SDK](https://github.com/wengmister/hand-tracking-sdk)、[xArm Python SDK](https://github.com/xArm-Developer/xArm-Python-SDK) 及对应的 XHand、RealSense 绑定。各个入口需要的 Python 依赖见[环境准备](docs/setup.md#按用途安装)。

## 运行前先分清入口

| 入口 | 不连接设备的方式 | 连接设备的条件 |
| --- | --- | --- |
| `collect_teleop.py` | `--print-config` | 正常启动即连接，`--no-record` 仍可控制真机 |
| `run_policy.py`、`run_policy_with_dagger.py` | `--print-config` 查看参数，`--check` 加载可信模型做预检 | 带检查点正常运行时连接，等待操作者开始 |
| `replay_episode.py` | 默认离线检查，亦可写 `--check` | **显式传入 `--execute` 后可直接开始运动** |
| `visualize_episode.py`、`export_zarr.py` | 始终离线 | 只读取录制或生成数据集 |

**真机操作前要独立确认硬件急停、工位净空和设备状态。** 本项目的关节约束和末端工作空间检查不做整机碰撞检测。示教、策略和人工接管期间，XHand 过流告警本身不会自动停止整套臂手。键盘 `Esc` 发出软件急停请求，不能替代硬件保护。

## 沿一条样本读源码

1. [观测快照](dexmani_real/observations/snapshot.py)记录这一拍已经可见的设备样本。[对齐算法](dexmani_real/observations/alignment.py)只从可见历史中取值。
2. [动作定义](dexmani_real/actions.py)区分控制器的原始请求与训练标签。[设备提交](dexmani_real/robots/xarm7_xhand.py)记录臂目标发布和手部写入结果。
3. [回执审核](dexmani_real/datasets/raw/actions.py)判断哪些命令可以使用。[监督筛选](dexmani_real/datasets/training/selection.py)再根据控制权和动作类型选出训练行。
4. [策略输入](dexmani_real/policies/inputs.py)复用观测定义。[动作调度](dexmani_real/policies/action_chunking.py)决定当前控制拍使用预测窗口中的哪一步。
