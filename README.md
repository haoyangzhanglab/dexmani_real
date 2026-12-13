# DexMani Real

DexMani Real 面向 xArm7 和 XHand 的真机灵巧操作研究，支持 VR 示教、训练数据构建、策略评估、DAgger 人工干预和轨迹回放。策略训练和模型推理由配套项目提供。[dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)

## 整体架构

传感器和机器人设备进程提供 RGB-D、VR、关节与触觉观测。遥操作将腕姿和手形映射为臂手目标，部署按模型所需的观测生成动作，回放读取已提交的关节目标。这些入口共享机器人接口、命令校验和停止机制。

```mermaid
flowchart TD
    sensors["RGB-D 相机 / VR"] --> obs["实验观测"]
    robot["xArm7 / XHand"] -->|实测反馈| obs
    obs --> teleop["VR 遥操作"]
    obs --> policy["策略部署 / DAgger"]
    teleop --> control["动作映射与设备控制"]
    policy --> control
    control -->|关节目标| robot
    obs --> raw["Raw 录制"]
    control -->|已提交的关节目标| raw
    raw -->|选取连续段| replay["轨迹回放"]
    replay --> control
    raw --> export["Zarr 导出"]
    raw -->|按特征需要| hoi["离线 HOI 标注"]
    hoi --> export
    export --> train["dexmani_policy 训练"]
    train -->|检查点| policy
```

### 核心模块

| 模块 | 职责 |
| --- | --- |
| [config](dexmani_real/config/) · [calibration](dexmani_real/calibration/) | 管理实验与设备配置，以及相机外参、桌面平面和 VR 朝向标定。 |
| [sensor](dexmani_real/sensor/) · [runtime](dexmani_real/runtime/) | 采集传感器观测，检查反馈时效，处理键盘操作和实验启停。 |
| [robot](dexmani_real/robot/) · [control](dexmani_real/control/) | 连接机械臂和灵巧手，处理逆运动学、关节限位、目标提交与回位。 |
| [geometry](dexmani_real/geometry/) · [perception](dexmani_real/perception/) | 计算坐标变换、运动学与点云特征，生成离线和在线的手物交互（HOI）观测。 |
| [teleop](dexmani_real/teleop/) | 提供 VR 腕部控制、手部重定向和键盘点动。 |
| [deployment](dexmani_real/deployment/) | 管理策略会话、模型推理、动作调度和 DAgger 控制交接。 |
| [data](dexmani_real/data/) · [replay](dexmani_real/replay/) | 管理 Raw 录制、训练数据导出和真机回放。 |

运动授权与跨进程停止信号由 [MotionAuthority](dexmani_real/robot/authority.py) 持有。设备观测的读取和时效检查在 [runtime/observation.py](dexmani_real/runtime/observation.py)，策略输入的特征投影和历史堆叠在 [deployment/policy_inputs.py](dexmani_real/deployment/policy_inputs.py)。

实验入口位于 [scripts](scripts/)，机器人模型、点云模板和提示音存放在 [assets](assets/)。

## 安装与配置

使用 Linux 和 Python 3.10 或以上版本，从仓库根目录可编辑安装并检查默认配置。实验脚本、URDF、网格与点云模板按源码仓库的目录布局读取。

```bash
python -m pip install -e '.[control,geometry,interactive,visualization]'
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

真机实验按所用设备安装 xArm Python SDK、XHand 的 `xhand_controller`、RealSense 的 `pyrealsense2` 和 VR SDK。策略部署还需在同一环境安装 `dexmani_policy`，例如从相邻检出运行 `python -m pip install -e ../dexmani_policy`。使用物体跟踪时，另行安装感知后端及模型权重。[VR SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33) · [感知后端安装](third_party/cordvip_geometry/README.md#安装)

用 `--config` 指定可信的实验配置文件，文件应提供 `CONFIG: RealConfig`。XHand 串口模式下，`hand.device_name` 填设备路径。EtherCAT 模式下，将 `hand.comm_type` 设为 `"ethercat"`，`hand.device_name` 填 Linux 网口名。两种模式都用 `hand.device_id` 选择设备。连接诊断可在手部连接空闲时运行 `python scripts/tools/control_xhand.py --config /path/to/experiment.py --read-only`。

XHand 的设备 ID、串口波特率和增益等整数参数使用 Python `int`。`hand.kp` 和 `hand.tor_max` 按 SDK 顺序填写 12 个整数的元组，如 `(100,) * 12`。

加载手部正运动学或碰撞模型时，程序会用独立的 `xhand_right.urdf` 核对组合模型中 12 个关节的父连杆、零位和运动轴。修改 URDF 或 SDK 关节表后，真机运行前仍需对照实物核对关节顺序、方向、零位和额定限位。

`hand.home_qpos_deg` 按 SDK 顺序填写 12 个有限关节角，单位为度。启用 XHand 时，HOME 必须位于配置的操作限位（弧度）内，`hand.home_tolerance_deg` 必须为有限正数。禁用 XHand 时，碰撞模型使用配置的固定 HOME，仍要求它位于硬件额定关节范围内。

## 实验流程

1. **标定与示教。** 用 `scripts/calibrate_vr_heading.py` 标定 VR 朝向。实验需要基座坐标系下的视觉特征时，用 `scripts/calibrate_camera.py` 标定相机外参。用 `scripts/collect_teleop.py` 采集 Raw。[VR 遥操作](docs/hand_retargeting.md)
2. **构建训练数据。** 需要物体点云时先准备任务资产并标注 Raw，再用 `scripts/export_zarr.py` 按策略所需字段导出 Zarr。[物体重建与 HOI](docs/object_reconstruction.md) · [训练数据导出](docs/data.md#导出训练数据)
3. **训练与部署。** 用 Zarr 在 `dexmani_policy` 中训练，再用 `scripts/run_policy.py` 加载检查点评估。需要人工纠正时，使用 `scripts/run_policy_with_dagger.py`。[策略部署](docs/policy_deployment.md) · [DAgger 人工干预](docs/dagger.md)
4. **检查与回放。** 用 `scripts/visualize_episode.py` 检查录制。需要在真机复现动作时，用 `scripts/replay_episode.py` 回放符合起点和目标要求的连续段。[实验数据与回放](docs/data.md)

键盘点动可单独运行 `python scripts/keyboard_jog.py`。**R** 回位，**Q** 退出，**Esc** 急停。

VR 标定和遥操作的语音提示使用 Linux 的 `aplay`（`alsa-utils`）。没有播放器时会打印警告，实验仍可继续。

启用 XHand 时，HOME 在回位目标的容差内确认手部停稳，再用该姿态检查机械臂的回位路径。稳定窗口至少包含 3 次不同查询，从观察到首个合格样本到末次查询起点须满 0.3 秒。CRC 中断或过流告警会打断该窗口。规划或执行期间，手部反馈失效或关节偏离该姿态超过 0.02 rad 时，本次回位会中止并确认停机。
