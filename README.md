# DexMani Real

DexMani Real 面向 xArm7 和 XHand 右手的真机灵巧操作研究，负责 VR 示教、训练数据构建、轨迹回放和策略评估。配套项目 `dexmani_policy` 负责策略训练和模型推理。

## 实验流程

| 实验指南 | 入口 | 结果 |
| --- | --- | --- |
| [采集 VR 示教](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 每轮保存一份原始录制（Raw），包含观测、VR 输入和已提交的臂手目标 |
| [检查与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) 和 [replay_episode.py](scripts/replay_episode.py) | 离线检查录制，或在真机上回放指定连续段 |
| [准备物体点云](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 生成任务模板和逐行标注 `hoi.h5`，仅物体点云实验需要 |
| [导出训练数据](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) | 按需选取观测和动作字段，每个连续段导出为一条训练轨迹 |
| [训练策略](docs/data.md#交给策略训练) | [dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy) | 从 Zarr 采样训练窗口，生成用于部署的检查点 |
| [评估策略](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 加载检查点，逐轮执行策略，可保存评测结果和 Raw |
| [采集人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 在策略运行中用 VR 接管，仅录制人工干预段，供下一轮训练使用 |

## 整体架构

```mermaid
flowchart TD
    sensors["VR 与 RGB-D 相机"] --> obs["实验观测"]
    robot["xArm7 与 XHand"] -->|实测关节与触觉| obs
    obs --> teleop["VR 遥操作"]
    obs --> policy["策略部署"]
    teleop --> control["臂手控制"]
    policy --> control
    control -->|关节目标| robot
    obs --> raw["Raw 录制"]
    control -->|提交回执| raw
    raw -->|选段回放| control
    raw -->|导出 Zarr| train["dexmani_policy 训练"]
    train -->|检查点| policy
```

### 核心模块

- **观测**由[传感器](dexmani_real/sensor/)和机器人独立采样。[运行时](dexmani_real/runtime/observation.py)按控制周期组合所需数据，保留各自的来源时间。
- **动作来源**取决于实验入口。[遥操作](dexmani_real/teleop/loop.py)根据腕姿和手形生成目标，[策略部署](dexmani_real/deployment/rollout.py)从预测序列中选取当前动作，[DAgger](dexmani_real/deployment/dagger.py)在两者之间交接。[回放](dexmani_real/replay/run.py)直接读取 Raw 中的关节目标。
- **臂手控制**共用 [Robot](dexmani_real/robot/system.py) 接口。末端目标先经[逆运动学](dexmani_real/control/ik.py)转换为关节目标。[xArm7](dexmani_real/robot/xarm7/) 默认以 100 Hz 跟随轨迹，[XHand](dexmani_real/robot/xhand/) 负责手部目标写入和关节、触觉反馈。
- **训练数据**来自[录制器](dexmani_real/data/recorder.py)配对保存的观测和提交结果。已提交目标用作动作标签，实测关节角描述机器人姿态。[离线导出](dexmani_real/data/export.py)和[在线策略输入](dexmani_real/deployment/policy_inputs.py)共用[运动学特征](dexmani_real/perception/features.py)和[场景点云处理](dexmani_real/perception/pointcloud.py)。

## 安装与配置

在 Linux、Python 3.10 或更高版本的环境中，从仓库根目录运行。以下两条 `--print-config` 命令只读取配置，不连接设备。

```bash
python -m pip install -e '.[control,geometry,interactive,visualization]'
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

- 按所用设备安装 xArm Python SDK、XHand 的 `xhand_controller`、RealSense 的 `pyrealsense2` 和 [VR 手部追踪 SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- VR 示教使用 Pinocchio 和 NLopt 求解手形。部署时还需在同一环境安装 `dexmani_policy`。若两个仓库位于同一父目录，可运行 `python -m pip install -e ../dexmani_policy`。
- 需要物体重建或跟踪时，按 [cordvip_geometry 安装说明](third_party/cordvip_geometry/README.md#安装)准备依赖和权重。

### 一份实验配置

默认值在 [RealConfig](dexmani_real/config/real.py) 中。用 `--config experiment.py` 加载一份定义了 `CONFIG` 的可信 Python 文件。采集、导出和部署可以共用这份文件，便于复现实验。以下示例启用手部关键点滤波。

```python
from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import HandRetargetingConfig

CONFIG = RealConfig(
    hand_retargeting=HandRetargetingConfig(landmark_filter="one_euro"),
)
```

用 `python scripts/collect_teleop.py --config experiment.py --print-config` 核对配置。连接前确认[机械臂](dexmani_real/config/xarm7.py)的 `arm.ip` 和[灵巧手](dexmani_real/config/xhand.py)的 `hand.device_id`、`hand.device_name`。串口模式填写设备路径，EtherCAT 模式将 `hand.comm_type` 设为 `"ethercat"` 并填写网口名。相机序列号和 VR 通信参数见[传感器配置](dexmani_real/config/sensor.py)。

### 标定与真机准备

**真机操作前请确认工作空间、关节限位和 HOME 姿态，启用硬件保护并保持物理急停可达。** [标定文件](dexmani_real/config/calibration_data/)对应具体设备和安装位置。更换设备或改变安装位置后，先复核相应标定。

| 标定 | 何时需要 | 从仓库根目录运行 |
| --- | --- | --- |
| VR 朝向 | VR 示教或 DAgger 接管 | `python scripts/calibrate_vr_heading.py` |
| 相机外参 | 生成基座系场景或物体点云，或模型读取相机外参 | `python scripts/calibrate_camera.py`，点动采集末端 ArUco 标记的多组观测 |
| 桌面平面 | 默认的 HOME 碰撞检查和场景点云去桌面 | `python scripts/tools/view_pointcloud.py`，按提示清空桌面、拟合并确认保存 |

标定相机外参前，将标记刚性固定在末端，拆下 XHand 或将其固定在配置的 HOME 姿态。

可用 `python scripts/keyboard_jog.py` 单独点动，按 **R** 回位、**Q** 退出、**Esc** 请求急停。启用 XHand 时，[整机回位](dexmani_real/robot/home.py)先让手部回位并停稳，再按实测手姿检查机械臂回位路径。
