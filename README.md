# DexMani Real

DexMani Real 用于 xArm7 搭配 XHand 右手的真机灵巧操作实验。它采集 VR 示教和 RealSense RGB-D 观测，构建训练集，在真机上执行策略并记录人工纠正。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责训练和模型推理。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> Raw["Raw 录制"]
    Raw --> Check["离线检查"]
    Check -->|按连续段导出| Data["Zarr 训练集"]
    Data --> Train["DexMani Policy 训练"]
    Train -->|检查点| Run["真机评估"]
    Run -->|DAgger 人工纠正| Raw
    Check -->|选取一段| Replay["真机回放"]
```

首次实验先完成[安装](#安装与配置)和[真机准备](#标定与真机准备)，再用一轮 `pick_apple` 示教走通采集、检查和导出。已有原始录制（Raw）时，可从离线检查开始。

| 实验指南 | 入口 | 主要结果 |
| --- | --- | --- |
| [VR 示教与手部重定向](docs/hand_retargeting.md) | [collect_teleop.py](scripts/collect_teleop.py) | 含观测、VR 输入和提交目标的 Raw |
| [离线检查与真机回放](docs/data.md#检查与真机回放) | [visualize_episode.py](scripts/visualize_episode.py) · [replay_episode.py](scripts/replay_episode.py) | 对照目标与实测轨迹，选取连续段回放 |
| [DP3 与 FlowMatch](docs/data.md#导出训练数据) | [export_zarr.py](scripts/export_zarr.py) | 两种关节策略共用 `--preset flowmatch` 导出的 Zarr 训练集 |
| [CordViP 与手物点云](docs/object_reconstruction.md) | [scripts/hoi/](scripts/hoi/) | 任务模板、物体位姿标注和手物点云训练集 |
| [开环对照](docs/data.md#读取开环对照窗口) | [iter_action_windows](dexmani_real/dataprocess/action_windows.py) | 留出示教上的动作预测误差 |
| [真机评估](docs/policy_deployment.md) | [run_policy.py](scripts/run_policy.py) | 每轮执行结果，可选保存 Raw |
| [DAgger 人工纠正](docs/dagger.md) | [run_policy_with_dagger.py](scripts/run_policy_with_dagger.py) | 可与原始示教合并的人工纠正片段 |

## 整体架构

[scripts/](scripts/) 提供实验入口，核心逻辑在 [dexmani_real/](dexmani_real/)。一次示教或评估会话可以运行多轮，每轮最多保存一份 Raw。暂停或切换控制权可能将一份 Raw 分成多个连续段。训练窗口和真机回放都以连续段为界。

| 核心模块 | 职责 |
| --- | --- |
| [teleop/](dexmani_real/teleop/) | 将腕姿和手形映射为臂手目标，组织 VR 采集、键盘点动和轨迹回放 |
| [deploy/](dexmani_real/deploy/) | 加载策略，组织每轮观测、预测、动作调度与人工接管 |
| [runtime/](dexmani_real/runtime/) | 管理示教和策略评估共用的会话、观测采样与录制流程 |
| [control/](dexmani_real/control/) | 求解逆运动学，规划回位路径并检查碰撞 |
| [devices/](dexmani_real/devices/) | 接入臂、手、相机和 VR，通过 [Robot](dexmani_real/devices/robot.py) 读取臂手反馈、提交目标和停止设备 |
| [storage/](dexmani_real/storage/) | 定义 Raw 格式，读写轨迹、图像、时间戳和物体标注 |
| [dataprocess/](dexmani_real/dataprocess/) | 检查轨迹、标注物体、按连续段导出 Zarr、读取开环对照窗口 |
| [geometry/](dexmani_real/geometry/) · [perception/](dexmani_real/perception/) | 为离线导出和在线推理提供同一套坐标变换、正运动学、点云和[特征定义](dexmani_real/perception/features.py) |

同一拍的动作可以沿两条路径追踪。

- **执行**　[遥操作](dexmani_real/teleop/teleoperator.py)或[策略控制循环](dexmani_real/deploy/rollout.py)产生目标，经设备接口提交。后续关节反馈反映机器人实际运动。
- **学习**　[录制器](dexmani_real/runtime/record.py)将本拍观测与随后完整提交的目标配对。[导出器](dexmani_real/dataprocess/export_zarr.py)据此生成动作标签，[在线输入](dexmani_real/deploy/inputs.py)按检查点要求组装观测历史。

## 安装与配置

建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。除特别说明外，各指南的命令都从本仓库根目录运行。按[项目依赖](pyproject.toml)安装控制、几何、交互和可视化组件。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

可编辑安装便于修改实验代码。wheel 包含机器人模型、碰撞与可视化网格、手部点云模板和提示音。命令行脚本和文档见仓库中的 [scripts/](scripts/) 和 [docs/](docs/)。

- **机械臂 IK**　`control` 包含 Pinocchio、Ruckig 和 DAQP 0.8.7。整机碰撞与手部跨指检查共用 hpp-fcl 2.4.4。
- **手部重定向**　带 XHand 的 VR 示教和 DAgger 接管需要 `control` 和 `retargeting`。后者安装 `dex-retargeting==0.4.6`，PyTorch 使用 CPU 版即可。
- **真机**　安装 xArm Python SDK、XHand `xhand_controller`，使用相机或 VR 时分别安装 `pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **训练与推理**　按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 准备相应模型的依赖。两个仓库并列时，可在需要加载策略的环境中运行 `python -m pip install -e ../dexmani_policy`。
- **物体重建与跟踪**　按 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装) 选择网格处理、RGB-D 跟踪或单图重建依赖。场景点云和手部点云可独立生成。

[RealConfig](dexmani_real/configs/real.py) 汇总实验配置。采集、导出和部署可用 `--config experiment.py` 加载定义了 `CONFIG` 的可信 Python 文件，示例见[执行模式](docs/policy_deployment.md#执行模式)。导出和部署应使用一致的特征配置。以下命令只打印声明值，不连接设备或加载检查点。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**通电操作前核对工作空间、关节限位和 HOME 姿态，启用硬件保护，保持物理急停可达。** 检查[机械臂地址](dexmani_real/configs/xarm7.py)、[手部通信](dexmani_real/configs/xhand.py)、[相机序列号和 VR 连接](dexmani_real/configs/sensor.py)。仓库中的[标定文件](dexmani_real/configs/calibration/)与具体安装位置有关，换设备或移动相机后应重新核对。

| 何时需要 | 操作 |
| --- | --- |
| VR 示教或人工接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，将操作者前方对齐到基座 +X 方向 |
| 将相机观测变换到基座系 | 拆下 XHand 或将其固定在 HOME 姿态，把 ArUco 标记刚性固定在末端。运行 [`python scripts/calibrate_camera.py`](scripts/calibrate_camera.py)，点动机械臂采集多组位姿 |
| HOME 路径检查或场景点云去桌面 | 完成相机外参标定后清空桌面，运行 [`python scripts/calibrate_table_plane.py`](scripts/calibrate_table_plane.py)，核对拟合结果再保存 |

单独检查设备时，运行 [`python scripts/tools/check_xhand.py`](scripts/tools/check_xhand.py) 读取手部反馈，或用 [`python scripts/tools/view_realsense.py --cloud processed`](scripts/tools/view_realsense.py) 查看场景点云。[keyboard_jog.py](scripts/keyboard_jog.py) 会驱动真机，可用于检查点动与回位。

**Esc 请求软件急停。** 停止时要核对机械臂是否停稳、手部保持是否得到确认。SDK 写入回执不能证明手指已停稳。出现过流、通信故障或停机未确认时，先检查设备和现场，再开始下一轮。

## 参考实现

xArm7 的微分逆运动学参考 [J-PARSE](https://jparse-manip.github.io/)，XHand 的向量重定向参考 [DexRoam 的右手配置](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)。本机映射见[从人手运动到臂手目标](docs/hand_retargeting.md#从人手运动到臂手目标)。

实验目录和策略部署参考 [Dexora](https://github.com/dexoravla/Dexora/tree/6f2869d61483774aa75cda4cd2260dc6a5faa783)，设备与模型接口参考 [EgoSteer](https://github.com/egosteer/robot-stack/tree/5af0c63f313db576612b94eb8010cf4cc73c7321/src)，臂手遥操作与录制参考 [LeFranX](https://github.com/wengmister/LeFranX/tree/a39906e6629f39490950fe8bd20f4f992ed74fd7)、[DexRoam](https://github.com/zhourui9813/DexRoam/tree/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon) 和 [LeRobot](https://github.com/huggingface/lerobot)。人工干预流程还参考了 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
