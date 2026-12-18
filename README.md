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

## xArm7 末端跟随

VR 示教、DAgger 接管、键盘点动和策略的 `action_ee` 共用 [Pink 微分逆运动学](dexmani_real/control/ik.py)。安装 `.[control]` 即包含 [`pin-pink`](https://pypi.org/project/pin-pink/4.2.0/) 和 DAQP。关节策略的 `action` 和已录制的关节目标回放直接走设备控制层。

开始跟随时从实测关节角锚定，用 Pink 的 `FrameTask` 跟踪基座系下的 `custom_eef_link`。随后沿用上次完整提交的臂目标，保留关节原始角度，跨过 ±π 时也不折返。首拍按名义周期估计目标变化率，之后用相邻两次臂邮箱的发布时间计算。试算、拒解和短暂等包都不推进参考。制动保持或控制权交接后重新锚定。仅因跳拍而另起的 Raw 段可以沿用控制参考。

**冗余自由度。** 同一末端位姿可以对应不同肘姿。用锚点处的雅可比零空间方向，按肩肘和腕部各自的自运动占比及关节代价，定义固定的臂形坐标。一维 `LinearHolonomicTask` 直接约束这个坐标相对锚点的偏差，减少反复转腕造成的累积漂移。远离锚点、当前自运动很难改变该坐标或关节接近限位时，减弱这项偏好。微小误差不触发回正，达到目标后保持当前构型。该坐标只在局部有效，末端闭合仍可能留下关节偏移。

**奇异点附近。** 当雅可比接近降秩时，减弱对单一零空间方向的依赖并增加阻尼。误差变小时逐步降低附加阻尼，保留至少四分之一。

**急反向与反馈滞后。** 每拍至多求解两次，两次 QP 共用关节行程、目标速度差和工作空间预算。`PostureTask` 提供阻尼，尽量延续带动末端的速度分量。若任一轴与反馈的偏差将超限，七轴净位移等比缩小，再用 FK 复核工作空间和相对原请求的误差降幅。

**贴边运动与离合制动。** 各关节到达目标时能相互抵消的位移，在独立制动时可能叠加。IK 用基座系雅可比把到各个边界面的距离换算成每个关节的正反向行程，扣除同向尚未跟上的位移。按 60 ms 时间常数减速，单拍最多使用剩余行程的约 63%。贴边转腕可能产生更大的瞬时跟踪误差。最终目标仍按真实 FK 检查名义工作区。起点已在边界外的轴只能保持或向内退回。上述局部估计不能保证整条伺服轨迹或真机都在界内。

| [实验配置](dexmani_real/configs/control.py) | 默认值 | 作用 |
| --- | --- | --- |
| `motion.ik_target_speed_deg_s` | 75°/s | 单轴目标变化率，同时受设备和 URDF 限速约束。16 Hz 下完整一拍最多变化约 4.69° |
| `motion.ik_max_joint_step_deg` | 5° | 单轴单拍上限，低频策略同样生效 |
| `motion.ik_workspace_margin_m` | 0.005 m | VR 和点动共用的指令内缩量。末端策略沿途保留余量，允许请求贴边位姿 |
| `motion.ik_max_rate_change_ratio` | 4/3 | 相邻两拍单轴目标速度之差最多为有效限速的该倍数。默认从 +75°/s 反向时，下一拍最多到 −25°/s。范围 (1, 2]，2 允许全速反向 |
| `motion.ik_max_tracking_error_deg` | 25° | 单轴目标与本拍关节反馈的允许偏差，包含反馈延迟和伺服插值滞后，需按实机校准 |
| `motion.ik_singularity_threshold` | 0.06 | 平移按 0.25 m 归一化后，几何雅可比的最小与最大奇异值之比低于阈值时增加阻尼 |

**可提交的局部步不保证目标可达。** 首次增量过小或 FK 验收失败时，撤掉臂形和速度偏好，沿原始误差方向缩步重试。重试保留阻尼和硬约束，仍要求与关节行程相称的末端改善。无法继续改善时返回 `ik_no_progress`，反馈限幅后无法继续改善时返回 `ik_tracking_limit`。普通示教遇到 `ik_no_progress` 只在旧目标有效期还够下一拍提交时重发，DAgger 人工控制尝试重新锚定。遇到 `ik_tracking_limit`，两种 VR 模式都制动保持，等待按 **V** 重新对齐。两类拒解都会使点动制动保持，末端策略拒绝动作并结束本轮。

**旧目标与反馈的偏差已经超限时终止当前控制。** 此时不会重发该目标或从反馈处直接跳到新解。请检查关节运动和反馈时延。求解器故障也会终止控制。[Ruckig 伺服层](dexmani_real/devices/arm/trajectory.py)限制参考轨迹的速度、加速度和 jerk。IK 检查目标关节和末端边界，未做整条路径的碰撞检查。

**VR 跟随时按空格离合暂停，移手后保持腕姿与手形稳定，按 V 对齐恢复。** 普通示教和 DAgger 人工纠正共用[腕姿映射与滤波](docs/hand_retargeting.md#从人手运动到臂手目标)。离合期间不录入动作，恢复时以实测臂姿和抓握为起点。策略自主运行时空格无效。

对照实验可在 `effective_parameters.motion` 和 `effective_parameters.ik_solver` 核对限速、任务权重、依赖版本和 URDF 摘要。实际跟踪误差仍需对照后续反馈。

## 标定与真机准备

**先核对工作空间、关节限位和 HOME 姿态，清空运动范围，启用硬件保护并保持物理急停可达。** 按现场修改[机械臂](dexmani_real/configs/xarm7.py)、[灵巧手](dexmani_real/configs/xhand.py)及[相机与 VR](dexmani_real/configs/sensor.py) 配置。更换设备或移动相机后，重新核对[标定文件](dexmani_real/configs/calibration/)。

| 场景 | 准备步骤 |
| --- | --- |
| 检查灵巧手 | `python scripts/tools/check_xhand.py` 默认只读。加 `--finger-id 7` 查看中指触觉 |
| VR 示教或接管 | [标定 VR 朝向](docs/hand_retargeting.md#对齐-vr-朝向)，将操作者正前方对齐基座 +X |
| 场景或物体点云 | 将 ArUco 标记刚性固定在末端，拆下 XHand 或固定在 HOME。运行 [`python scripts/calibrate_camera.py`](scripts/calibrate_camera.py) 点动机械臂，采集多组位姿求相机外参 |
| HOME 路径检查或场景去桌面 | 完成相机标定后清空桌面，用 [`python scripts/calibrate_table_plane.py`](scripts/calibrate_table_plane.py) 拟合桌面。确认后保存，用 `python scripts/tools/view_realsense.py --cloud processed` 查看结果 |

**[键盘点动](scripts/keyboard_jog.py)和 `python scripts/tools/check_xhand.py --move` 都会驱动真机。** 点动时按 **R** 回位、**Esc** 请求软件急停。独立手部检查依次执行 HOME → fist → palm → V → OK → HOME，palm 使用 HOME 姿态。按 **Ctrl+C** 中断，已尝试写入时程序会请求保持。

点动触发 `ik_tracking_limit` 后，请松开所有点动键。程序等待臂进程取走制动指令，并用连续新鲜反馈确认停稳。收到可重新点动的提示后再按键，从实测位置重新锚定。持续按键或直接换方向不会自动恢复运动。

停机后核对机械臂是否停稳、手部保持是否得到确认。SDK 回执无法证明手指已停稳。遇到过流、通信异常或停机未确认时，先核查设备与现场。

## 参考实现

- 相对映射和重新对齐参考 [BeaVR 的 xArm7 控制器](https://github.com/ARCLab-MIT/beavr-bot/blob/8b30c7610e4963b1d9d0f4b65f0ede2d4b6eeee8/src/beavr/teleop/components/operator/robots/xarm7_operator.py)。平滑和限速参考 Unitree XR Teleoperate 的[关节滤波](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm_ik.py)及[目标限速](https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm.py)。本项目在 IK 前过滤腕姿，在 Pink 和伺服层约束关节运动。
- 机械臂使用 [Pink](https://github.com/pink-kinematics/pink) 求解微分逆运动学，XHand 向量重定向参考 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)。
- IK 的关节权重、等比缩步和目标与反馈偏差约束分别参考 [Mink 正则化](https://kevinzakka.github.io/mink/api/tasks.html)、[ssik Tracker](https://personalrobotics.cs.washington.edu/ssik/teleop/) 和 [Dimos 末端跟随](https://github.com/dimensionalOS/dimos/blob/main/dimos/control/tasks/pose_target_ik.py#L551-L609)。
- 关节回位和换向测试参考 [De Luca 与 Oriolo 的闭合路径研究](https://www.diag.uniroma1.it/~labrob/pub/papers/IEEE_RA97_NHRedund.pdf)和 [Flacco 等的关节约束研究](https://www.diag.uniroma1.it/~labrob/pub/papers/ICRA12_RedundancySNS.pdf)。阻尼和零空间引导参考 [Sugihara 的残差阻尼](https://www.jstage.jst.go.jp/article/jrsj/29/3/29_3_269/_article/-char/en)、[Wu 等的奇异区平滑过渡](https://elib.dlr.de/204082/1/ICRA24_1513_FI_copyright.pdf)和 [Tan 等的遥操作预印本](https://arxiv.org/abs/2610.16855)。这里采用带软姿态偏好的局部 QP，无法保证任意闭合路径都回到原臂形。
- 部署与接管参考 [EgoSteer 的观测快照](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L905-L996)、[控制权切换](https://github.com/egosteer/robot-stack/blob/5af0c63f313db576612b94eb8010cf4cc73c7321/src/model_interface/model_interface/model_interface_node.py#L1106-L1158)、[Dexora 的分段推理](https://github.com/dexoravla/Dexora/blob/6f2869d61483774aa75cda4cd2260dc6a5faa783/deploy/dexora_inference_zmq.py#L234-L344) 和 [PF-DAG](https://github.com/XiaohanLei/PF-DAG)。
- 采集与录制参考 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/ego_wholebody_mocap/main.py#L205-L275)、[LeFranX](https://github.com/wengmister/LeFranX/tree/a39906e6629f39490950fe8bd20f4f992ed74fd7)、[ManiUniCon](https://github.com/Universal-Control/ManiUniCon) 和 [LeRobot](https://github.com/huggingface/lerobot)。
