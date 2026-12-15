# DexMani Real

DexMani Real 用于 **xArm7 与 XHand 右手**的真机灵巧操作实验。它采集 VR 示教和 RealSense RGB-D 观测，构建训练集，并在真机上回放轨迹、评估策略和采集人工纠正。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责模型训练和推理。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> RAW["Raw 录制"]
    RAW -->|按连续段导出| Z["Zarr 训练集"]
    Z --> T["DexMani Policy 训练"]
    T -->|检查点| P["真机评估"]
    P -->|DAgger 人工纠正| RAW
    RAW -->|选取单段| R["真机回放"]
```

各指南以 `pick_apple` 为例。首次实验先完成[安装与配置](#安装与配置)和[标定](#标定与真机准备)，录制一轮示教，离线核对图像、实测关节角和动作目标，再批量采集。

使用场景点云训练 DP3 或 FlowMatch 时，可以直接从示教导出训练集。使用手物点云训练 CordViP 时，先准备物体模板并标注位姿。

| 实验步骤 | 入口 | 结果 |
| --- | --- | --- |
| [VR 示教与手部重定向](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 包含观测、VR 输入和已提交目标的 Raw 录制 |
| [检查与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 离线核对轨迹，按需在真机回放 |
| [物体重建与跟踪](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 任务模板与每帧物体位姿 |
| [导出与训练](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) · DexMani Policy | Zarr 训练集与策略检查点 |
| [策略部署与评估](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 每轮的执行结果，可选保存 Raw |
| [DAgger 人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 可与原始示教合并的人工纠正片段 |

## 整体架构

[experiments/](dexmani_real/experiments/) 组织实验流程。采集和评估由[会话](dexmani_real/experiments/session.py)管理设备与操作，按[单轮实验](dexmani_real/experiments/episode.py)保存各自的轨迹和结果。示教、策略评估和回放共用机器人控制接口。DAgger 可以在同一轮内切换策略与人工控制。

| 环节 | 核心模块与职责 |
| --- | --- |
| 观测 | [sensors/](dexmani_real/sensors/) 汇集臂手反馈、RGB-D 和 VR 输入，保留各路采样时间 |
| 特征 | [geometry/](dexmani_real/geometry/) 提供运动学和坐标变换。[perception/](dexmani_real/perception/) 为离线导出和在线推理提供相同的特征定义与点云处理 |
| 目标生成 | [teleop/](dexmani_real/teleop/) 映射腕姿，[retargeting/](dexmani_real/retargeting/) 求解手指关节角。[policy/](dexmani_real/policy/) 组织观测历史并调度预测动作。回放直接读取已录制目标 |
| 执行 | [control/](dexmani_real/control/) 负责末端逆运动学和回位规划。[robot/](dexmani_real/robot/) 提交臂手目标并读取设备反馈 |
| 数据 | [data/](dexmani_real/data/) 将观测与随后提交的目标配对写入 Raw，导出时保留连续段边界和示范来源 |

## 安装与配置

建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。以下命令从仓库根目录运行。可编辑安装使程序能直接使用仓库中的机器人模型、点云模板和音频资源。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,geometry,interactive,visualization]'
```

- **真机实验**　按设备安装 xArm Python SDK、XHand `xhand_controller`、RealSense `pyrealsense2` 和 [VR 手部追踪 SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **策略训练与部署**　按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 准备训练环境。部署时真机环境也需要该包和所用模型的依赖。两个仓库并列时可运行 `python -m pip install -e ../dexmani_policy`。
- **物体点云**　按 [CordViP 几何后端说明](third_party/cordvip_geometry/README.md#安装)准备重建或跟踪所需的依赖与权重。

### 实验配置

[RealConfig](dexmani_real/config/real.py) 汇总设备、控制、感知和策略执行参数。以下命令只打印配置，不连接设备或加载模型。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

采集、导出和部署均可通过 `--config experiment.py` 加载定义了 `CONFIG = RealConfig(...)` 的可信 Python 文件。导出与部署应使用一致的特征配置，示例见[策略执行配置](docs/policy_deployment.md#执行模式)。

### 标定与真机准备

**启动真机前核对工作空间、关节限位和 HOME 姿态，启用硬件保护并保持物理急停可达。** 检查[机械臂 IP](dexmani_real/config/xarm7.py)、[手部通信参数](dexmani_real/config/xhand.py)、[相机序列号和 VR 连接](dexmani_real/config/sensor.py)。设备或安装位置变化后重新核对[标定结果](dexmani_real/config/calibration_data/)。

| 标定 | 操作 | 用途 |
| --- | --- | --- |
| [VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向) | 面向基座 +X 方向，运行 `python scripts/calibrate_vr_heading.py` | 将腕部运动映射到机器人基座系 |
| 相机外参 | 拆下 XHand 或将其固定在 HOME 姿态，在末端刚性固定 ArUco 标记。运行 `python scripts/calibrate_camera.py`，点动机械臂采集多组位姿 | 将相机观测变换到基座系 |
| 桌面平面 | 完成相机标定后清空桌面，运行 `python scripts/tools/view_pointcloud.py`，按提示拟合并保存 | HOME 路径碰撞检查和场景点云去桌面 |

可用 `python scripts/keyboard_jog.py` 单独点动真机。按 **R** 回位、**Q** 退出、**Esc** 请求急停。整机回位时先让 XHand 回位并停稳，再根据实测手姿检查机械臂的回位路径。

## 参考实现

- 遥操作与数据采集参考 [LeFranX](https://github.com/wengmister/LeFranX)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon) 和 [LeRobot](https://github.com/huggingface/lerobot)。
- 策略部署与人工干预参考 [Dexora](https://github.com/dexoravla/Dexora)、[EgoSteer](https://github.com/egosteer/robot-stack)、[DexRoam](https://github.com/zhourui9813/DexRoam) 和 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
