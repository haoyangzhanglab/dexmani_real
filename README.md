# DexMani Real

DexMani Real 用 xArm7、XHand 右手和 RealSense 完成灵巧操作实验。操作者先用 VR 示教，再用录制数据训练策略，最后在真机上评估或接管纠正。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责训练和模型推理，本仓库负责采集、特征构建、实时控制与实验记录。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> Raw["原始录制 Raw"]
    Raw -->|检查并分段导出| Zarr["Zarr 数据集"]
    Zarr --> Train["策略训练"]
    Train -->|检查点| Run["真机评估"]
    Run -->|DAgger 人工纠正| Raw
    Raw -->|选取一段| Replay["真机回放"]
```

首次实验先完成[安装](#安装与配置)和[标定](#标定与真机准备)。建议先采集一轮 `pick_apple`，检查动作方向、录制内容和分段，再批量采集。已有 Raw 或检查点时可直接从对应步骤开始。

| 目标 | 入口 | 产物 |
| --- | --- | --- |
| [采集 VR 示教](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | `episodes/pick_apple/episode_*` |
| [检查录制与回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 目标与实测轨迹对照，可选择单段回放 |
| [DP3 与 FlowMatch](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) → [训练](docs/data.md#共用数据集训练-dp3-和-flowmatch) | 两种策略可共用的 Zarr、各自的检查点 |
| [CordViP 与手物点云](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) → [导出](docs/object_reconstruction.md#标注与导出) → [训练](docs/object_reconstruction.md#训练-cordvip) | 物体模板、位姿标注、Zarr 和检查点 |
| [开环对照](docs/data.md#读取开环对照窗口) | [iter_action_windows](dexmani_real/dataprocess/action_windows.py) | 留出示教上的预测误差 |
| [真机评估](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 每轮结果，可选录制自主轨迹 |
| [DAgger 人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 可追加到训练集的人工示范段 |

## 整体架构

[实验入口](scripts/)读取 [RealConfig](dexmani_real/configs/real.py)。示教和评估共用两层状态管理。[会话](dexmani_real/runtime/session.py)管理设备和操作者输入，可连续运行多轮。[单轮实验](dexmani_real/runtime/episode.py)管理本轮的控制时限、录制和停止。

| 环节 | 核心模块 | 职责 |
| --- | --- | --- |
| 采样 | [devices](dexmani_real/devices/) · [runtime](dexmani_real/runtime/observation.py) | 每个控制周期读取臂手反馈和所需传感器数据，组成一拍观测，保留各来源时间 |
| 生成目标 | [teleop](dexmani_real/teleop/teleoperator.py) · [deploy](dexmani_real/deploy/rollout.py) | 示教时映射腕姿与手形，策略运行时从预测序列中选取本拍动作，回放时读取已录制的目标 |
| 执行 | [control](dexmani_real/control/) · [Robot](dexmani_real/devices/robot.py) | 末端目标先经逆运动学转成关节角。三种流程共用关节目标提交、反馈和停机接口 |
| 数据构建 | [storage](dexmani_real/storage/) · [dataprocess](dexmani_real/dataprocess/) | 保存观测和提交结果，按连续段构建训练集。动作标签来自完整提交的目标，实际运动看后续反馈 |

[在线组帧](dexmani_real/deploy/inputs.py)和[离线导出](dexmani_real/dataprocess/conversion.py)共用[特征定义](dexmani_real/perception/features.py)与[几何变换](dexmani_real/geometry/)，使关节顺序、坐标系和单位一致。每轮最多保存一份 Raw，暂停或重新接管可能产生多个连续段。**训练窗口和回放以连续段为界，训练集与验证集按整份 Raw 划分。**

[导出训练动作](docs/data.md#选择动作监督)默认选择人工示教和 DAgger 纠正中的新动作。自主轨迹使用 `--supervision policy`，保留等待、重发和告警行做诊断使用 `--supervision all`。遥操作和部署都用一次 **Q** 保存退出。收到 VR 跟踪暂停提示后，确认跟踪已恢复再按 **V**。

## 安装与配置

除特别说明外，各指南的命令都从本仓库根目录运行。建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。按 [pyproject.toml](pyproject.toml) 安装控制、几何、交互和可视化组件。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- 真机控制另需 xArm Python SDK 和 XHand 的 `xhand_controller`。相机使用 `pyrealsense2`，VR 使用 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- 训练与推理按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 安装模型依赖。两仓库并列时，在加载策略的环境中运行 `python -m pip install -e ../dexmani_policy`。
- 物体重建与位姿跟踪另需 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。只使用场景点云或手部点云可跳过这一步。

采集、导出和部署可通过 `--config experiment.py` 加载定义了 `CONFIG` 的可信 Python 文件。建议同一实验共用一份配置，示例见[执行模式](docs/policy_deployment.md#执行模式)。以下命令只打印声明值，不连接设备或加载检查点。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**先核对工作空间、关节限位和 HOME 姿态，清空运动范围，启用硬件保护并保持物理急停可达。** 按现场修改[机械臂](dexmani_real/configs/xarm7.py)、[灵巧手](dexmani_real/configs/xhand.py)及[相机与 VR](dexmani_real/configs/sensor.py) 配置。更换设备或移动相机后，重新核对[标定文件](dexmani_real/configs/calibration/)。

| 场景 | 准备步骤 |
| --- | --- |
| 检查灵巧手 | `python scripts/tools/check_xhand.py` 默认只读。加 `--finger-id 7` 查看中指触觉 |
| VR 示教或接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，将操作者正前方对齐基座 +X |
| 场景或物体点云 | 将 ArUco 标记刚性固定在末端，拆下 XHand 或固定在 HOME。运行 [`python scripts/calibrate_camera.py`](scripts/calibrate_camera.py) 点动机械臂，采集多组位姿求相机外参 |
| HOME 路径检查或场景去桌面 | 完成相机标定后清空桌面，用 [`python scripts/calibrate_table_plane.py`](scripts/calibrate_table_plane.py) 拟合桌面。确认后保存，用 `python scripts/tools/view_realsense.py --cloud processed` 查看结果 |

**[键盘点动](scripts/keyboard_jog.py)和 `python scripts/tools/check_xhand.py --move` 都会驱动真机。** 点动时按 **R** 回位、**Esc** 请求软件急停。独立手部检查依次执行 HOME → fist → palm → V → OK → HOME，palm 使用 HOME 姿态。按 **Ctrl+C** 中断，已尝试写入时程序会请求保持。

停机后核对机械臂是否停稳、手部保持是否得到确认。SDK 回执无法证明手指已停稳。遇到过流、通信异常或停机未确认时，先核查设备与现场。

## 参考实现

- 臂手控制参考 [J-PARSE](https://jparse-manip.github.io/) 的微分逆运动学与 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml) 的 XHand 向量重定向。
- 部署与接管参考 [EgoSteer 的观测快照](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L905-L996)、[控制权切换](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L1106-L1158)、[Dexora 的分段推理](https://github.com/dexoravla/Dexora/blob/6f2869d61483774aa75cda4cd2260dc6a5faa783/deploy/dexora_inference_zmq.py#L234-L344) 和 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
- 采集与录制参考 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/main.py#L205-L275)、[LeFranX](https://github.com/wengmister/LeFranX/tree/a39906e6629f39490950fe8bd20f4f992ed74fd7)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon) 和 [LeRobot](https://github.com/huggingface/lerobot)。
