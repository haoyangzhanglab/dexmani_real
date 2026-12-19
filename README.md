# DexMani Real

DexMani Real 用 **xArm7、XHand 右手和 RealSense** 完成灵巧操作的真机实验。操作者用 VR 采集示教，导出 Zarr 交给 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练，再用本仓库部署检查点、评估任务表现或采集人工纠正。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> Raw["Raw 录制"]
    Raw -->|筛选与分段| Zarr["Zarr 数据集"]
    Zarr --> Train["DexMani Policy 训练"]
    Train -->|检查点| Run["真机评估"]
    Run -->|DAgger 人工纠正| Raw
    Raw --> Review["离线检查与分段回放"]
```

首次实验建议完成[安装](#安装与配置)和[标定](#标定与真机准备)，再用 `pick_apple` 试录一轮。对照图像、目标关节角和实测轨迹，确认腕部方向、手指开合与接触时刻，再批量采集。

| 实验阶段 | 入口 | 结果 |
| --- | --- | --- |
| [VR 示教](docs/hand_retargeting.md) | `scripts/collect_teleop.py` | 原始示教保存在 `episodes/<任务名>/` |
| [检查与回放](docs/data.md#检查与真机回放) | `scripts/visualize_episode.py`、`scripts/replay_episode.py` | 核对观测与提交结果，可选取一个连续段回放 |
| [准备手物点云](docs/object_reconstruction.md)（可选） | `scripts/hoi/` | 固定物体模板与每轮的位姿标注 |
| [导出、训练与开环评估](docs/data.md#导出训练数据) | `scripts/export_zarr.py`、`dexmani_policy.train` | Zarr 数据集、策略检查点、留出示教上的预测误差 |
| [部署与评估](docs/policy_deployment.md) | `scripts/run_policy.py` | 逐轮评测结果，可选保存自主轨迹 |
| [DAgger 纠正](docs/dagger.md) | `scripts/run_policy_with_dagger.py` | 人工接管片段，可并入下一轮训练集 |

## 整体架构

[会话](dexmani_real/runtime/session.py)连接设备并管理多轮实验。[每一轮](dexmani_real/runtime/episode.py)按控制周期读取观测、选择目标并提交动作。传感器独立采样，模型推理与录制写盘分别运行。控制循环保留各路来源时间，决定本拍是否执行动作。

| 核心模块 | 在实验中的职责 |
| --- | --- |
| [设备](dexmani_real/devices/) 与 [运行时](dexmani_real/runtime/) | 读取臂手反馈，通过[共享快照](dexmani_real/runtime/streams.py)获取相机、点云和 VR 输入，协调控制权与录制 |
| [遥操作](dexmani_real/teleop/) 与 [策略部署](dexmani_real/deploy/) | 将腕姿和手形映射成臂手目标，或从预测序列中选择当前动作。DAgger 在两者间交接控制权 |
| [运动控制](dexmani_real/control/) 与 [Robot](dexmani_real/devices/robot.py) | 求解末端目标，检查反馈与运动约束，协调臂手提交、保持和停止 |
| [感知](dexmani_real/perception/) 与 [几何](dexmani_real/geometry/) | 在线部署和离线导出共用[特征定义](dexmani_real/perception/features.py)、正运动学、坐标变换与点云处理 |
| [存储](dexmani_real/storage/) 与 [数据处理](dexmani_real/dataprocess/) | 按轮保存 Raw，按连续段构造训练样本，保留从 Zarr 到原始录制的对应关系 |

**预测、提交与实测各有用途。** 控制循环从预测序列中选取目标。臂目标已发布、手部写入按时确认且状态检查通过，才算完成臂手联合提交。[训练标签](docs/data.md#选择动作监督)取自合格的提交目标，是否到位要看后续实测反馈。

### xArm7 末端跟随

VR、[键盘点动](scripts/keyboard_jog.py)和末端策略跟随基座系下的 `custom_eef_link` 目标位姿，通过 [Pink 逆运动学](dexmani_real/control/ik.py)求解机械臂关节角。关节策略和轨迹回放直接给出关节目标。两条路径都由 [Ruckig](dexmani_real/devices/arm/trajectory.py)生成连续的机械臂关节参考。

## 安装与配置

推荐 Linux x86_64、Python 3.10 和 C++ 编译器。从仓库根目录安装[采集、控制和可视化依赖](pyproject.toml)。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- **硬件接入**　按设备安装 xArm Python SDK、`xhand_controller`、`pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **训练与部署**　两仓库并列时，在训练或加载检查点的环境中运行 `python -m pip install -e ../dexmani_policy`。
- **物体网格与跟踪**　按需安装 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。普通场景点云可直接由 RGB-D 生成。

采集、导出和部署可通过 `--config experiment.py` 共用[实验配置](dexmani_real/configs/real.py)。在可信的 Python 文件中定义 `CONFIG = RealConfig(...)`，只覆盖[需要调整的参数](docs/policy_deployment.md#执行模式)。以下命令可离线查看默认配置。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**运行真机前，清空运动范围，核对关节限位、HOME 姿态、工作空间和物理急停。** 示教启动时已启用的 XHand 会自动回位。真机回放通过检查后直接执行，无需按 B。请先做[离线检查](docs/data.md#真机回放)。

| 场景 | 准备工作 |
| --- | --- |
| 连接臂手 | 核对 [xArm7](dexmani_real/configs/xarm7.py) 和 [XHand](dexmani_real/configs/xhand.py) 配置。[check_xhand.py](scripts/tools/check_xhand.py) 默认检查反馈，`--move` 会驱动手指 |
| VR 示教或接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应基座 +X |
| 使用场景或物体点云 | 采集前固定末端 ArUco 标记，拆下 XHand 或固定在 HOME。用 [calibrate_camera.py](scripts/calibrate_camera.py) 点动真机、采样并求相机外参 |
| HOME 路径检查或场景去桌面 | 完成外参标定后清空桌面，用 [calibrate_table_plane.py](scripts/calibrate_table_plane.py) 拟合桌面。可用 [view_realsense.py](scripts/tools/view_realsense.py) 加 `--cloud processed` 查看点云 |

设备安装位置改变后重新核对[标定](dexmani_real/configs/calibration/)。`pointcloud.remove_table` 只影响场景点云，HOME 路径检查使用 `environment.table_plane_path`。局部碰撞检查无法保证整条路径无碰撞。

**Esc 请求软件急停，已发出的目标仍可能施力。** 发生过流或保持失败时，先确保物体有支撑，再按[异常恢复流程](docs/hand_retargeting.md#过流与通信异常)处理。
