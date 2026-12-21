# DexMani Real

DexMani Real 用 xArm7、XHand 右手和 RealSense 采集灵巧操作示教，将录制转换为训练数据，并在真机上执行和评估策略。[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责采样训练窗口、归一化、模型训练和推理。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> Raw["按轮保存 Raw"]
    Raw --> Review["检查录制"]
    Review --> Export["按连续段导出 Zarr"]
    Review --> Replay["可选真机回放"]
    Export --> Train["Policy 训练"]
    Train -->|检查点| Eval["真机评估"]
    Eval -->|DAgger 人工纠正| Raw
```

首次实验先完成[安装与配置](#安装与配置)和[真机准备](#标定与真机准备)。下表列出 [scripts/](scripts/) 下的主要入口。各专题以 `pick_apple` 为例，可以替换成自己的任务名。

| 实验阶段 | 主要入口与产物 |
| --- | --- |
| [采集示教](docs/hand_retargeting.md) | `collect_teleop.py` 记录观测和动作，每轮保存到 `episodes/<任务名>/episode_*/` |
| [检查与回放](docs/data.md#检查与真机回放) | `visualize_episode.py` 对照图像、目标和实测，`replay_episode.py` 可执行选定的连续段 |
| [准备手物点云](docs/object_reconstruction.md)（可选） | `scripts/hoi/` 从物体网格生成模板，为每轮录制标注物体位姿 |
| [导出与训练](docs/data.md#导出训练数据) | `export_zarr.py` 生成训练集和留出集，Policy 用训练集学习，在留出集上做开环对照 |
| [部署与评估](docs/policy_deployment.md) | `run_policy.py` 加载检查点，按轮记录真机执行结果 |
| [采集人工纠正](docs/dagger.md) | `run_policy_with_dagger.py` 保存人工接管片段，用于下一轮训练 |

## 整体架构

[运行时](dexmani_real/runtime/)管理设备和实验会话。一次会话可连续进行多轮实验，每轮从待命开始，结束后停止运动并完成录制。相机、VR、机械臂和灵巧手各自更新，控制循环按固定周期读取观测，保留各路数据的来源时间。

| 职责 | 核心模块 | 关键行为 |
| --- | --- | --- |
| 构建观测 | [几何](dexmani_real/geometry/) · [感知](dexmani_real/perception/) | 在线部署和离线导出共用坐标变换、正运动学、点云处理和[特征定义](dexmani_real/perception/features.py) |
| 生成目标 | [遥操作](dexmani_real/teleop/) · [策略部署](dexmani_real/deploy/) | 遥操作将腕姿与手形映射为臂手目标。部署时从策略预测的动作序列中逐步选取目标。DAgger 在两者之间交接控制权 |
| 执行动作 | [运动控制](dexmani_real/control/) · [设备](dexmani_real/devices/) | [Robot](dexmani_real/devices/robot.py) 检查反馈、限位和步长，协调臂手提交、保持、停止与回位 |
| 构建数据集 | [存储](dexmani_real/storage/) · [数据处理](dexmani_real/dataprocess/) | Raw 将动作前的观测与当拍提交结果配对。导出时按监督来源和所需字段筛选，保留连续段与原始行号的对应关系 |

### 从目标到实测

VR、[键盘点动](scripts/keyboard_jog.py)和末端策略指定基座系下 `custom_eef_link` 的位姿，通过 [Pink 逆运动学](dexmani_real/control/ik.py)求出臂关节目标。关节策略和回放直接提供关节目标。两条路径都由[机械臂控制器](dexmani_real/devices/arm/controller.py)使用 [Ruckig](dexmani_real/devices/arm/trajectory.py) 生成连续的关节参考。XHand 使用 12 轴绝对关节目标。

**提交目标后，还需核对设备侧的确认和后续实测。** 例如，操作者请求的末端位姿可能需要多个控制周期才能到达。[训练标签](docs/data.md#选择动作监督)取自各周期符合条件的已提交目标，是否到位由后续关节反馈判断。

## 安装与配置

建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。下文和各专题中的命令均从本仓库根目录运行。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- 按所用设备安装 xArm Python SDK、`xhand_controller`、`pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- 训练或部署时，将两仓库并列放置，在相应环境中运行 `python -m pip install -e ../dexmani_policy`。开环对照和真机部署需要在同一环境中导入两个包。
- 需要物体点云时再安装 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。

采集、导出和部署通过 [RealConfig](dexmani_real/configs/real.py) 共享实验配置。在可信的 Python 文件中定义 `CONFIG = RealConfig(...)`，用 `--config experiment.py` 加载，见[异步执行示例](docs/policy_deployment.md#执行模式)。以下命令仅打印配置，不连接设备。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**项目没有软件碰撞检测。** 末端工作空间只约束末端位置，无法排除臂手自碰或与桌面、物体碰撞。先清空运动范围，检查回位路径和物理急停。**Esc** 请求软件急停，已发出的指令仍可能施力。

| 使用条件 | 准备工作 |
| --- | --- |
| 所有真机实验 | 核对 [xArm7](dexmani_real/configs/xarm7.py) 和 [XHand](dexmani_real/configs/xhand.py) 的连接、关节限位、HOME 姿态及[工作空间](dexmani_real/configs/control.py)。[手部检查脚本](scripts/tools/check_xhand.py)默认读取反馈，加 `--move` 会驱动手指 |
| 使用场景或物体点云 | 将 ArUco 标记刚性固定在末端，拆下 XHand 或固定在 HOME 姿态。运行 [calibrate_camera.py](scripts/calibrate_camera.py) 点动机械臂并标定相机外参 |
| 场景点云需要去桌面（默认） | 完成外参标定后清空桌面，运行 [calibrate_table_plane.py](scripts/calibrate_table_plane.py)。用 [view_realsense.py](scripts/tools/view_realsense.py) 加 `--cloud processed` 检查效果 |
| VR 示教或人工接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应基座 +X |

相机移动后重新标定外参和桌面。末端重装后核对[机器人模型](assets/robots/xhand/xarm7_xhand_right.urdf)与实际安装关系。

示教和策略部署启动后进入待命。**[真机回放](docs/data.md#真机回放)加 `--execute` 后通过检查即运动，无需按 B。** 采集和策略运行时，XHand 单独过流只打印告警，臂手可能继续运动。请检查物体支撑、堵转与设备保护状态，详见[过流与通信异常](docs/hand_retargeting.md#过流与通信异常)。
