# DexMani Real

用 VR 操作 xArm7 和 XHand 右手，配合 RealSense 采集示教。DexMani Real 负责真机采集、数据导出、回放和策略评估，[DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 负责训练和推理。

## 实验流程

第一次使用时，先完成[安装与配置](#安装与配置)和[标定与真机准备](#标定与真机准备)。建议先录一轮短示教，核对腕部方向、手指开合和相机画面，再批量采集。以下指南统一以 `pick_apple` 为例。

| 目标 | 操作指南 |
| --- | --- |
| 采集示教 | [标定 VR 朝向，录制第一轮](docs/hand_retargeting.md)。每轮原始数据（Raw）保存在 `episodes/pick_apple/` 下 |
| 检查录制 | [查看图像、动作目标与关节实测](docs/data.md#检查录制)。需要复现一段动作时再做[真机回放](docs/data.md#真机回放) |
| 训练策略 | [按整轮划分数据，导出 Zarr 并训练 DP3](docs/data.md#导出训练数据)。用留出的示教做[开环对照](docs/data.md#开环对照) |
| 评估策略 | [离线预检后连接真机](docs/policy_deployment.md)，按轮记录任务结果 |
| 用人工纠正改进策略 | [用 VR 接管并追加示教](docs/dagger.md)。整轮保留，只把独立的人工纠正段用于训练 |

使用 CordViP 等需要物体点云的策略时，在导出前[准备物体网格、模板与跟踪标注](docs/object_reconstruction.md)。DP3 使用场景点云，可跳过这一步。

**旧版数据仅供归档。** 当前版本更新了观测对齐和动作标签的定义。请重新采集、导出和训练，再部署新检查点。

## 安装与配置

建议使用 Linux x86_64、Python 3.10 和 C++ 编译器。所有示例命令均从本仓库根目录运行。

```bash
python -m pip install --config-settings=minimum-version=0.9 ruckig==0.17.3
python -m pip install -e '.[control,retargeting,geometry,interactive,visualization]'
```

- **真机设备**　按需安装 xArm Python SDK、`xhand_controller`、`pyrealsense2` 和 [Hand Tracking SDK](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)。
- **策略训练与部署**　将两个仓库放在同一父目录，在使用策略的环境中运行 `python -m pip install -e ../dexmani_policy`。开环对照和部署需要在同一环境中导入两个包。
- **物体点云**　按需安装 [cordvip_geometry](third_party/cordvip_geometry/README.md#安装)。

以下命令只显示配置，不连接设备。

```bash
python scripts/collect_teleop.py --print-config
python scripts/run_policy.py --print-config
```

自定义配置可参考[异步执行示例](docs/policy_deployment.md#执行模式)，通过 `--config experiment.py` 加载可信的 Python 文件。采集、导出和部署时应保持相机和点云设置一致。

## 离线回归

安装上述控制与重定向依赖，以及 `pytest`、`ruff` 和 `mypy` 后，可在仓库根目录运行以下检查。测试只使用离线输入，不会连接设备。`pytest` 默认收集本仓 `tests/` 下的用例。

```bash
python -m pytest -q
ruff check dexmani_real scripts tests
ruff format --check dexmani_real scripts tests
MYPYPATH="$PWD/../dexmani_policy" python -m mypy --follow-imports=silent dexmani_real scripts tests
```

类型检查还依赖相邻 Policy 源码、设备 SDK 和第三方库的类型声明。离线回归不验证真机运动、通信延迟或完整策略推理。

## 标定与真机准备

**本项目没有软件碰撞检测。** 末端工作空间约束无法排除臂手自碰或与桌面、物体碰撞。操作前检查运动范围、回位路径和物理急停。**Esc** 只能请求软件急停，已发出的指令仍可能施力。

| 使用场景 | 开始前检查 |
| --- | --- |
| 所有真机实验 | 核对 [xArm7](dexmani_real/configs/xarm7.py) 和 [XHand](dexmani_real/configs/xhand.py) 的连接、关节限位、回位姿态及[工作空间](dexmani_real/configs/control.py)。`python scripts/tools/check_xhand.py` 默认只读反馈，加 `--move` 会驱动手指 |
| 场景或物体点云 | 采集前标定相机外参。拆下 XHand 或将其固定在回位姿态，将 ArUco 标记刚性固定在末端。运行 `python scripts/calibrate_camera.py` 进入点动标定模式，先核对程序提示的标记字典、编号和边长 |
| 场景点云去桌面（默认） | 标定外参后清空桌面，运行 `python scripts/calibrate_table_plane.py`，再用 `python scripts/tools/view_realsense.py --cloud processed` 检查点云 |
| VR 示教或人工接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，使操作者正前方对应机器人基座 +X |

相机移动后重新标定外参和桌面。末端重装后核对[机器人模型](assets/robots/xhand/xarm7_xhand_right.urdf)与实际安装关系。

**示教和策略评估按 B 开始。真机回放使用 `--execute` 时，通过检查就会运动。** 示教、策略执行和人工接管期间，XHand 单独报过流时臂手仍可能运动，详见[过流与通信异常](docs/hand_retargeting.md#过流与通信异常)。
