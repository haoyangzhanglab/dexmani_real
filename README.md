# DexMani Real

用 xArm7、XHand 右手和 RealSense 采集灵巧操作示教，部署策略并评估真机表现。**DexMani Real 负责采集、特征构建和真机执行**，[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责划分数据、采样窗口、归一化、训练与推理。

## 实验流程

```mermaid
flowchart LR
    VR["VR 示教"] --> Raw["每轮 Raw"]
    Raw -->|筛选与分段| Data["Zarr 连续段"]
    Data --> Train["Policy 训练"]
    Train -->|检查点| Run["真机评估"]
    Run -->|DAgger 人工纠正| Raw
    Raw --> Review["检查与回放"]
```

先完成[安装](#安装与配置)和[标定](#标定与真机准备)。下面以 `pick_apple` 为例，入口脚本均在 [scripts/](scripts/) 下。建议先录一轮，核对腕部方向、手指开合、接触时刻和目标跟随情况，再批量采集。

| 步骤 | 入口与产物 |
| --- | --- |
| [采集 VR 示教](docs/hand_retargeting.md) | `collect_teleop.py` 把每轮原始观测与动作记录到 `episodes/pick_apple/` |
| [检查与回放](docs/data.md#检查与真机回放) | `visualize_episode.py` 对照图像、目标与实测。`replay_episode.py` 可回放一个连续段 |
| [准备手物点云](docs/object_reconstruction.md)（可选） | `scripts/hoi/` 准备任务模板，为录制标注物体位姿 |
| [导出、训练与开环评估](docs/data.md#导出训练数据) | `export_zarr.py` 生成训练集和留出集。用 `dexmani_policy.train` 训练策略，再在留出集上比较预测误差 |
| [部署与评估](docs/policy_deployment.md) | `run_policy.py` 加载检查点，记录每轮执行结果 |
| [采集 DAgger 纠正](docs/dagger.md) | `run_policy_with_dagger.py` 保存人工接管片段，合并到下一轮训练集 |

## 整体架构

[运行时](dexmani_real/runtime/)管理设备和多轮实验。关节、相机、触觉与 VR 独立更新。每个控制周期先读取观测，再由当前控制方给出目标，最后提交动作并记录结果。

| 环节 | 核心模块与职责 |
| --- | --- |
| 目标生成 | [遥操作](dexmani_real/teleop/)将腕姿和手形映射为臂手目标。[部署](dexmani_real/deploy/)从模型预测中逐步选择动作。DAgger 在两者间切换控制权 |
| 运动执行 | [运动控制](dexmani_real/control/)求解末端目标。[Robot](dexmani_real/devices/robot.py)统一检查反馈和运动约束，协调臂手提交、保持与停止 |
| 观测构建 | [感知](dexmani_real/perception/)和[几何](dexmani_real/geometry/)为在线部署与离线导出提供相同的坐标变换、正运动学和[特征定义](dexmani_real/perception/features.py) |
| 数据构建 | [存储](dexmani_real/storage/)保存每轮 Raw。[数据处理](dexmani_real/dataprocess/)按监督来源、动作提交结果和观测时效筛选连续段，保留原始行号 |

### xArm7 末端跟随

VR、[键盘点动](scripts/keyboard_jog.py)和末端策略给出基座系下 `custom_eef_link` 的目标位姿，经 [Pink 逆运动学](dexmani_real/control/ik.py)求解臂关节角。关节策略和回放直接给出关节目标。两条路径都用 [Ruckig](dexmani_real/devices/arm/trajectory.py) 生成连续的臂关节参考。

**提交成功只说明指令已交给控制系统。** [训练标签](docs/data.md#选择动作监督)取自符合条件的提交目标。判断机器人是否到位，要看后续实测反馈。

## 安装与配置

推荐 Linux x86_64、Python 3.10 和 C++ 编译器。本文及各专题的命令均从本仓库根目录运行。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- 按硬件安装 xArm Python SDK、`xhand_controller`、`pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- 训练或部署时，将两仓库并列放置，在相应环境中运行 `python -m pip install -e ../dexmani_policy`。运行开环对照脚本的环境需同时安装两仓库。
- 需要物体位姿时再安装 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。普通场景点云可直接由 RGB-D 生成。

采集、导出和部署可共用一份[实验配置](dexmani_real/configs/real.py)。在可信的 Python 文件中定义 `CONFIG = RealConfig(...)`，通过 `--config experiment.py` 加载，见[异步执行示例](docs/policy_deployment.md#执行模式)。可离线查看默认值。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

## 标定与真机准备

**先清空运动范围，核对关节限位、HOME 姿态、工作空间和物理急停。** 示教和策略部署启动后进入待命。[回放](docs/data.md#真机回放)加 `--execute` 后通过检查即运动，无需按 B。

1. **连接臂手**　核对 [xArm7](dexmani_real/configs/xarm7.py) 与 [XHand](dexmani_real/configs/xhand.py) 配置。[check_xhand.py](scripts/tools/check_xhand.py) 默认检查反馈，`--move` 会驱动手指。
2. **标定相机外参**　使用场景或物体点云时，将 ArUco 标记刚性固定在末端，拆下 XHand 或将其固定在 HOME 姿态。运行 [calibrate_camera.py](scripts/calibrate_camera.py) 点动真机、采样并求解外参。
3. **标定桌面**　外参标定后清空桌面，运行 [calibrate_table_plane.py](scripts/calibrate_table_plane.py)。用 [view_realsense.py](scripts/tools/view_realsense.py) 加 `--cloud processed` 检查场景点云。即使保留点云中的桌面，HOME 路径检查仍使用单独的桌面配置。
4. **对齐 VR**　示教或人工接管前，[标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应基座 +X。

安装位置改变后重新核对[标定](dexmani_real/configs/calibration/)。局部碰撞检查无法保证整条路径安全。**Esc 请求软件急停，已发出的目标仍可能施力。** 发生过流或保持失败时，先确保物体有支撑，再按[异常恢复流程](docs/hand_retargeting.md#过流与通信异常)处理。
