# DexMani Real

DexMani Real 面向 xArm7 和 XHand 右手的真机灵巧操作研究，支持 VR 示教、训练数据构建、轨迹回放、策略评估和人工纠正。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责训练和模型推理。

## 实验流程

```mermaid
flowchart LR
    demo["VR 示教"] --> raw["Raw 录制"]
    raw -->|按连续段导出| dataset["Zarr 训练集"]
    dataset --> train["策略训练"]
    train -->|检查点| policy["真机评估"]
    policy -->|DAgger 人工纠正| raw
    raw -->|选段| replay["真机回放"]
```

首次使用时，完成[安装与标定](#安装与配置)后先采集一轮示教。离线检查原始录制（Raw）中的观测和关节目标，再批量采集。真机回放是可选步骤。

| 实验步骤 | 入口 | 结果 |
| --- | --- | --- |
| [采集示教](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 每轮最多保存一份 Raw，包含观测、VR 输入和已提交目标 |
| [检查与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 离线查看录制，或让真机执行一个连续段 |
| [生成物体点云](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 任务模板和逐行位姿标注，仅 `object_pointcloud` 需要 |
| [导出与训练](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) | 每个连续段导出为一条训练轨迹，交给 `dexmani_policy` |
| [评估策略](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 记录各轮时长、停止原因和推理耗时，可选录制 Raw |
| [采集人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 在策略运行中接管，只把人工示范写入 Raw |

## 整体架构

遥操作和策略评估共用[实验会话](dexmani_real/runtime/session.py)。设备在会话开始时连接，按 **B** 开始一轮。每轮等待观测就绪后进入控制，结束时停机并处理录制。两条主流程的差别在于如何生成下一步目标。

| 环节 | 核心模块与职责 |
| --- | --- |
| 读取观测 | [传感器](dexmani_real/sensors/)和[机器人](dexmani_real/robot/)独立采样。[观测模块](dexmani_real/runtime/observation.py)组合每个控制周期所需的数据，保留各自的来源时间。 |
| 遥操作 | [示教循环](dexmani_real/teleop/episode.py)将腕部运动映射到末端位姿，通过[逆运动学](dexmani_real/control/ik.py)求解臂关节目标。手指目标由[手部重定向](dexmani_real/retargeting/)生成。 |
| 策略评估 | [评估循环](dexmani_real/deployment/rollout.py)根据观测历史预测动作序列，逐步[解码](dexmani_real/deployment/actions.py)为臂手目标。末端策略与遥操作共用逆运动学求解器。 |
| 执行动作 | 遥操作、部署和回放都通过 [Robot](dexmani_real/robot/system.py) 提交关节目标。[xArm7](dexmani_real/robot/xarm7/) 默认以 100 Hz 跟随轨迹，[XHand](dexmani_real/robot/xhand/) 负责手指控制和触觉反馈。 |
| 构建数据 | [录制器](dexmani_real/runtime/recorder.py)将观测与动作提交结果配对保存。[离线导出](dexmani_real/data/export.py)和[在线输入](dexmani_real/deployment/observations.py)共用[运动学](dexmani_real/geometry/)与[感知特征](dexmani_real/perception/)。 |

## 安装与配置

建议使用 Linux x86_64 和 Python 3.10。以下命令从仓库根目录运行。可编辑安装便于直接使用仓库中的 URDF、网格和点云模板。从源码构建 [Ruckig](https://github.com/pantor/ruckig/blob/v0.17.3/pyproject.toml) 需要 C++ 编译器。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,geometry,interactive,visualization]'
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

两条 `--print-config` 命令只显示配置，不连接设备或加载策略。其他依赖按实验选择。

- **真机与传感器**需要对应的 xArm Python SDK、XHand `xhand_controller`、RealSense `pyrealsense2` 和 [VR 手部追踪 SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **策略部署**需要在运行真机的环境中安装 `dexmani_policy`。两个仓库并列时可运行 `python -m pip install -e ../dexmani_policy`。
- **物体重建与跟踪**需要按[几何后端安装说明](third_party/cordvip_geometry/README.md#安装)准备依赖和权重。

### 一份实验配置

[RealConfig](dexmani_real/config/real.py) 汇总设备、控制和感知参数。下面的 `experiment.py` 在默认配置上启用手部关键点滤波。

```python
from dexmani_real.config.real import RealConfig
from dexmani_real.config.teleop import HandRetargetingConfig

CONFIG = RealConfig(hand_retargeting=HandRetargetingConfig(landmark_filter="one_euro"))
```

采集、导出和部署均可传入 `--config experiment.py`。配置文件会作为 Python 代码执行，只加载可信文件。可先用 `python scripts/collect_teleop.py --config experiment.py --print-config` 核对参数。

### 标定与真机准备

**连接前核对工作空间、关节限位和 HOME 姿态，启用硬件保护并保持物理急停可达。** 检查[机械臂 IP](dexmani_real/config/xarm7.py)、[灵巧手通信方式、设备名和 ID](dexmani_real/config/xhand.py)，以及[相机序列号和 VR 通信参数](dexmani_real/config/sensor.py)。更换设备或移动安装位置后，重新核对[标定数据](dexmani_real/config/calibration_data/)。

| 标定 | 适用场景 | 操作 |
| --- | --- | --- |
| VR 朝向 | 示教和人工接管 | 面向基座 +X 方向，运行 `python scripts/calibrate_vr_heading.py` |
| 相机外参 | 基座系场景点云、物体点云或相机外参输入 | 将 ArUco 标记刚性固定在末端，拆下 XHand 或将其固定在 HOME 姿态。运行 `python scripts/calibrate_camera.py` 点动机械臂，采集多组位姿 |
| 桌面平面 | 默认的 HOME 碰撞检查和场景点云去桌面 | 完成相机外参标定后清空桌面，运行 `python scripts/tools/view_pointcloud.py`，按提示拟合并保存 |

`python scripts/keyboard_jog.py` 可单独点动真机，按 **R** 回位、**Q** 退出、**Esc** 请求急停。启用 XHand 时，[整机回位](dexmani_real/control/homing.py)先让手部回位并停稳，再按实测手姿检查机械臂回位路径。

## 参考实现

- 遥操作与采集参考 [LeFranX](https://github.com/wengmister/LeFranX/blob/a39906e6629f39490950fe8bd20f4f992ed74fd7/src/lerobot/teleoperators/franka_fer_xhand_vr/franka_fer_xhand_vr_teleoperator.py#L208-L226)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon/blob/85c6f2e32ecf9f2bed62d202b058c39623444686/maniunicon/policies/quest.py#L235-L275) 和 [LeRobot](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_record.py)。
- 策略执行与人工接管参考 [Dexora](https://github.com/dexoravla/Dexora/blob/6f2869d61483774aa75cda4cd2260dc6a5faa783/deploy/dexora_inference_zmq.py#L317-L347)、[EgoSteer](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L557-L580)。同类 xArm7 与 XHand 实验流程见 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
