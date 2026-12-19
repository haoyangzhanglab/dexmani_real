# DexMani Real

DexMani Real 用 xArm7、XHand 右手和 RealSense 采集灵巧操作示教，构建训练数据，并在真机上评估和纠正策略。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 读取导出的 **Zarr 数据集**进行训练。部署时，Real 通过 Policy 的 `PolicyRuntime` 加载检查点、请求预测并执行动作。

## 实验流程

```mermaid
flowchart LR
    Demo["VR 示教"] --> Raw["Raw 录制"]
    Raw -->|筛选与分段| Data["Zarr 数据集"]
    Data --> Train["DexMani Policy 训练"]
    Train -->|检查点| Run["真机评估"]
    Run -->|DAgger 人工纠正| Raw
    Raw -->|选取连续段| Replay["轨迹回放"]
```

第一次实验建议先完成[安装](#安装与配置)和[现场准备](#标定与真机准备)，用 `pick_apple` 试录一轮。先对照图像、关节目标和实测轨迹，确认腕部方向、手指开合与接触时刻，再批量采集。

| 想做什么 | 从哪里开始 | 得到什么 |
| --- | --- | --- |
| 用 VR 示教 | [校准朝向、录制和换位](docs/hand_retargeting.md) | `episodes/pick_apple/episode_*` 中的原始录制 |
| 检查一轮动作 | [离线查看与真机回放](docs/data.md#检查与真机回放) | 连续段、目标与实测的对照 |
| 训练和比较策略 | [导出 Zarr、训练和开环评估](docs/data.md#导出训练数据) | 训练集、检查点和留出示教上的预测误差 |
| 使用 CordViP | [准备物体模板和位姿标注](docs/object_reconstruction.md) | 固定点序的手部与物体点云 |
| 评估检查点 | [部署预检、执行模式和评测](docs/policy_deployment.md) | 逐轮结果、执行时序和可选的自主轨迹 |
| 纠正策略 | [DAgger 接管与交还](docs/dagger.md) | 可合并到下一轮训练集的人工纠正片段 |

## 整体架构

一次[会话](dexmani_real/runtime/session.py)连接设备，可连续进行多轮实验。[每轮](dexmani_real/runtime/episode.py)从采集观测开始，由操作者或策略生成目标，提交给同一套臂手控制接口。回放直接读取录制中的关节目标。

| 模块 | 核心职责 |
| --- | --- |
| [devices](dexmani_real/devices/) · [runtime](dexmani_real/runtime/) | 读取臂手、相机和 VR，按控制周期组合观测，保留各自的来源时间 |
| [teleop](dexmani_real/teleop/) · [deploy](dexmani_real/deploy/) | 将腕姿和手形映射为目标，或从模型预测的动作序列中选取一步。DAgger 在两者间切换 |
| [control](dexmani_real/control/) · [Robot](dexmani_real/devices/robot.py) | 求解末端目标，检查关节限位、步长和反馈时效，协调臂手提交、保持与停止 |
| [perception](dexmani_real/perception/) · [geometry](dexmani_real/geometry/) | 在线部署和离线导出共用[特征定义](dexmani_real/perception/features.py)、坐标变换与点云处理 |
| [storage](dexmani_real/storage/) · [dataprocess](dexmani_real/dataprocess/) | 按轮保存 Raw，按连续段导出训练样本，保留每段的原始来源 |

**动作目标与实际运动分开记录。** 机械臂目标已发布、手部写入按时确认且状态检查通过，才算一次完整提交。训练标签来自合格的提交目标，机器人是否达到目标要看后续反馈。

### xArm7 末端跟随

VR、[键盘点动](scripts/keyboard_jog.py)和末端策略通过 [Pink 逆运动学](dexmani_real/control/ik.py)跟随基座系下的 `custom_eef_link`。关节策略和回放直接给出关节目标。两条路径都由 [Ruckig 伺服层](dexmani_real/devices/arm/trajectory.py)生成连续关节参考。局部限位和碰撞检查无法保证整条路径无碰撞。

## 安装与配置

以下命令均从本仓库根目录运行。建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。采集、控制与可视化环境的依赖见 [pyproject.toml](pyproject.toml)。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- 按设备安装 xArm Python SDK、XHand 的 `xhand_controller`、RealSense 的 `pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- 在训练或加载检查点的环境中安装 DexMani Policy。两仓库并列时运行 `python -m pip install -e ../dexmani_policy`。采集和导出可独立运行。
- 需要物体网格或位姿跟踪时，再安装 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。

采集、导出和部署可共用 `--config experiment.py`。在可信的 Python 文件中定义 `CONFIG = RealConfig(...)`，从[实验配置](dexmani_real/configs/real.py)选择要调整的字段。以下命令只显示配置，不连接设备。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**启动前先清空运动范围，核对关节限位、HOME 姿态和工作空间，确认硬件保护与物理急停可用。** 示教启动时会让已启用的 XHand 回位。策略部署连接后进入待命。真机回放通过检查后直接执行，无需按 B。

| 使用场景 | 准备工作 |
| --- | --- |
| 连接臂手 | 核对 [xArm7](dexmani_real/configs/xarm7.py) 和 [XHand](dexmani_real/configs/xhand.py) 配置。`python scripts/tools/check_xhand.py` 默认只读，`--move` 会驱动手指 |
| VR 示教或接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应基座 +X |
| 场景或物体点云 | 采集前固定末端 ArUco 标记，拆下 XHand 或固定在 HOME。运行 [calibrate_camera.py](scripts/calibrate_camera.py) 点动真机，采集多组位姿求外参 |
| HOME 路径检查或场景去桌面 | 完成相机标定后清空桌面，运行 [calibrate_table_plane.py](scripts/calibrate_table_plane.py)。用 `python scripts/tools/view_realsense.py --cloud processed` 查看结果 |

设备或安装位置改变后，重新核对[现场标定](dexmani_real/configs/calibration/)。**Esc 请求软件急停，不能撤回已发命令或保证手部卸力。** 遇到过流或保持失败，先确保物体有支撑，再按[异常恢复流程](docs/hand_retargeting.md#过流与通信异常)处理。
