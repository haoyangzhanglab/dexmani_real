# DexMani Real

DexMani Real 面向 **xArm7 和 XHand 右手**的真机灵巧操作研究，负责 VR 示教、训练数据构建、轨迹回放和策略评估。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 读取 Zarr 数据集训练策略，并在部署时提供模型推理接口。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> RAW["Raw 录制"]
    RAW -->|按连续段导出| Z["Zarr 训练集"]
    Z --> T["策略训练"]
    T -->|检查点| P["真机评估"]
    P -->|DAgger 人工纠正| RAW
    RAW -->|选择一段| R["轨迹回放"]
```

以下指南以 `pick_apple` 为例。首次实验先完成[安装](#安装与配置)与[标定](#标定与真机准备)，录一轮示教并离线检查，再批量采集。

| 实验指南 | 脚本入口 | 主要用途 |
| --- | --- | --- |
| [VR 遥操作与手部重定向](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 保存观测、VR 输入和已提交目标，形成原始录制（Raw） |
| [检查与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 离线查看轨迹，按需在真机回放 |
| [物体重建与跟踪](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 为物体点云准备任务模板和位姿标注 |
| [导出与训练](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) | 将 Raw 的每个连续段导出为一条训练轨迹 |
| [策略部署与评估](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 加载策略，记录每轮评估结果，可选录制 Raw |
| [DAgger 人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 在策略运行中接管，采集纠正示范 |

## 整体架构

[experiments/](dexmani_real/experiments/) 组织实验。示教、策略评估和回放共用设备控制接口，区别在于关节目标的来源。一次采集或评估会话可连续运行多轮。

| 环节 | 核心模块与职责 |
| --- | --- |
| 读取观测 | [sensors/](dexmani_real/sensors/) 汇集机器人反馈、RGB-D 和 VR 输入，保留各路来源时间 |
| 构建特征 | [geometry/](dexmani_real/geometry/) 提供运动学和坐标变换。离线导出和在线推理共用 [perception/](dexmani_real/perception/) 中的特征定义 |
| 生成动作 | [teleop/](dexmani_real/teleop/) 映射腕姿，[retargeting/](dexmani_real/retargeting/) 求解手指关节角。[policy/](dexmani_real/policy/) 组织观测历史，调度并解码预测动作。回放直接读取已录制的关节目标 |
| 执行控制 | [control/](dexmani_real/control/) 负责末端逆运动学和回位规划。[robot/](dexmani_real/robot/) 提交臂手目标并读取实测反馈 |
| 构建数据集 | [data/](dexmani_real/data/) 将观测与随后提交的目标配对写入 Raw，导出 Zarr 时保留轨迹边界与来源 |

## 安装与配置

建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。以下命令均从仓库根目录运行。两条 `--print-config` 命令只显示配置，不连接设备或加载模型。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,geometry,interactive,visualization]'
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

- 按设备安装 xArm Python SDK、XHand `xhand_controller`、RealSense `pyrealsense2` 和 [VR 手部追踪 SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- 部署策略时，在真机环境中安装 DexMani Policy。两个仓库并列时运行 `python -m pip install -e ../dexmani_policy`。
- 使用物体点云时，按[几何后端说明](third_party/cordvip_geometry/README.md#安装)准备依赖和权重。

### 实验配置

[RealConfig](dexmani_real/config/real.py) 汇总设备、运动、感知和策略执行参数。采集、导出和部署均可用 `--config experiment.py` 加载实验配置。配置文件会作为 Python 代码执行，请只加载可信文件。

```python
# experiment.py
from dexmani_real.config.perception import PointCloudConfig
from dexmani_real.config.real import RealConfig

CONFIG = RealConfig(pointcloud=PointCloudConfig(num_points=1024, remove_table=True))
```

上例显式指定场景点云的采样点数和去桌面选项。导出与部署应使用一致的预处理配置。

### 标定与真机准备

**启动前核对工作空间、关节限位和 HOME 姿态，启用硬件保护并保持物理急停可达。** 检查[机械臂 IP](dexmani_real/config/xarm7.py)、[手部通信参数](dexmani_real/config/xhand.py)、[相机序列号和 VR 连接](dexmani_real/config/sensor.py)。设备或安装位置变化后，重新核对[标定结果](dexmani_real/config/calibration_data/)。

| 标定 | 用途 | 操作 |
| --- | --- | --- |
| [VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向) | 示教与人工接管 | 面向基座 +X 方向，运行 `python scripts/calibrate_vr_heading.py` |
| 相机外参 | 基座系场景点云、物体点云及外参输入 | 拆下 XHand 或将其固定在 HOME 姿态，在末端刚性固定 ArUco 标记。运行 `python scripts/calibrate_camera.py`，点动机械臂采集多组位姿 |
| 桌面平面 | HOME 路径碰撞检查与场景点云去桌面（默认启用） | 完成相机标定后清空桌面，运行 `python scripts/tools/view_pointcloud.py`，按提示拟合并保存 |

可用 `python scripts/keyboard_jog.py` 单独点动真机，按 **R** 回位、**Q** 退出、**Esc** 请求急停。整机回位时先让 XHand 回位并停稳，再用实测手姿检查机械臂的回位路径。

## 参考实现

- VR 遥操作与采集见 [LeFranX](https://github.com/wengmister/LeFranX)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon) 和 [LeRobot](https://github.com/huggingface/lerobot)。
- 策略部署与人工干预见 [Dexora](https://github.com/dexoravla/Dexora)、[EgoSteer](https://github.com/egosteer/robot-stack) 和 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
