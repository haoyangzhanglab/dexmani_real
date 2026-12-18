# DexMani Real

DexMani Real 用 xArm7、XHand 右手和 RealSense 采集灵巧操作示教，构建训练数据，并在真机上评估和纠正策略。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责训练和模型推理，本仓库负责从传感器观测到机器人执行的实验流程。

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

首次实验先完成[安装与配置](#安装与配置)和[现场准备](#标定与真机准备)。建议用 `pick_apple` 试录一轮，核对腕部方向、手指开合、图像和可用连续段长度，再批量采集。

| 实验阶段 | 入口 | 预期结果 |
| --- | --- | --- |
| [VR 示教](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 每轮最多保存一份 Raw，包含观测和臂手目标 |
| [检查与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 离线对照目标与实测，按需选一段真机回放 |
| [导出与训练](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) | DP3 和 FlowMatch 可共用一份 Zarr |
| [CordViP 手物点云](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 物体模板、位姿标注和手物点云 |
| [开环对照](docs/data.md#读取开环对照窗口) | [iter_action_windows](dexmani_real/dataprocess/action_windows.py) | 在留出的示教上比较动作预测 |
| [真机评估](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 逐轮结果、执行时序和可选的自主轨迹 |
| [DAgger 纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 可与基础示教合并训练的人工纠正片段 |

## 整体架构

[会话](dexmani_real/runtime/session.py)负责设备、传感器和操作者输入，一次连接可以运行多轮。[单轮实验](dexmani_real/runtime/episode.py)负责开始、控制、录制和停止。示教与策略部署共用这套流程，区别在于如何从观测生成目标。

| 环节 | 核心模块 | 数据流 |
| --- | --- | --- |
| 采样 | [devices](dexmani_real/devices/) · [runtime](dexmani_real/runtime/observation.py) | 每个控制周期组合关节反馈和所需传感器数据，保留各来源的采样或接收时间 |
| 生成目标 | [teleop](dexmani_real/teleop/teleoperator.py) · [deploy](dexmani_real/deploy/rollout.py) | 遥操作分别映射腕姿和手形，策略从预测序列中选一步，DAgger 在两者间切换 |
| 执行 | [control](dexmani_real/control/) · [Robot](dexmani_real/devices/robot.py) | 将末端目标转换为关节角。示教、部署和回放共用目标提交、反馈与停机接口 |
| 记录与导出 | [storage](dexmani_real/storage/) · [dataprocess](dexmani_real/dataprocess/) | 将观测与本拍提交结果配对，按来源和连续段构建训练集 |

**动作标签取完整提交的目标，实际运动看后续反馈。** [在线组帧](dexmani_real/deploy/inputs.py)和[离线导出](dexmani_real/dataprocess/conversion.py)共用[特征定义](dexmani_real/perception/features.py)和[几何变换](dexmani_real/geometry/)。同一份 Raw 可以产生多个训练段。训练窗口按段采样，训练集和验证集按整份 Raw 划分。

### xArm7 末端跟随

VR、DAgger 人工控制、键盘点动和末端策略 `action_ee` 共用 [Pink 微分逆运动学](dexmani_real/control/ik.py)，跟踪基座系下的 `custom_eef_link`。关节策略 `action` 和轨迹回放直接使用关节目标。

跟随从实测臂姿开始，后续以上一次完整提交的目标为参考。求解器限制每步关节变化、工作空间和跟踪偏差，并尽量保持原有臂形。[Ruckig 伺服层](dexmani_real/devices/arm/trajectory.py)再生成连续的关节参考轨迹。控制权切换或制动恢复后，系统从实测状态重新对齐。

[运动参数](dexmani_real/configs/control.py)决定末端跟随的速度与边界。局部求解无法保证整条运动路径无碰撞，也无法保证末端返回原位时肘部完全复位。

## 安装与配置

以下指南默认在本仓库根目录运行。建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。完整的采集、控制与可视化环境按 [pyproject.toml](pyproject.toml) 安装。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- **真机与传感器**需要 xArm Python SDK、XHand 的 `xhand_controller`、RealSense 的 `pyrealsense2`。VR 输入使用 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **训练与推理**按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 安装模型依赖。两仓库并列时，在加载模型的环境中执行 `python -m pip install -e ../dexmani_policy`。
- **物体重建与跟踪**使用 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。仅使用场景点云或手部点云时可以跳过。

采集、导出和部署都支持 `--config experiment.py`。请在可信的 Python 文件中定义 `CONFIG = RealConfig(...)`。建议同一实验共用一份[配置](dexmani_real/configs/real.py)，只修改需要对照的[手部映射](docs/hand_retargeting.md#手部实验配置)或[策略执行参数](docs/policy_deployment.md#执行模式)。以下命令只显示声明值，不连接设备或加载模型。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**先核对工作空间、关节限位和 HOME 姿态，清空运动范围，启用硬件保护并保持物理急停可达。** 核对[机械臂](dexmani_real/configs/xarm7.py)、[灵巧手](dexmani_real/configs/xhand.py)和[传感器](dexmani_real/configs/sensor.py)配置。更换设备或调整安装位置后，重新核对[标定文件](dexmani_real/configs/calibration/)。

| 使用场景 | 准备工作 |
| --- | --- |
| 检查 XHand | `python scripts/tools/check_xhand.py` 默认只读，加 `--finger-id 7` 查看中指触觉。`--move` 会驱动手指 |
| VR 示教或接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应基座 +X |
| 场景或物体点云 | 采集前将 ArUco 标记刚性固定在末端，拆下 XHand 或固定在 HOME。运行 [calibrate_camera.py](scripts/calibrate_camera.py) 点动机械臂，采集多组位姿求外参 |
| HOME 路径检查或场景去桌面 | 相机标定后清空桌面，运行 [calibrate_table_plane.py](scripts/calibrate_table_plane.py)。用 `python scripts/tools/view_realsense.py --cloud processed` 查看结果 |

[键盘点动](scripts/keyboard_jog.py)会驱动真机，按 **R** 回位。触发跟踪保护后松开点动键，等停稳提示再操作。示教和部署中按 **Esc** 请求软件急停。停机后确认机械臂已停稳、手部保持已确认。遇到过流、通信故障或停止状态不明时，先检查设备与现场。
