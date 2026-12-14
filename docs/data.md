# 从 Raw 录制到训练轨迹

一次录制保存为一个 `episode_*` 目录。录制期间若发生跟踪暂停或控制中断，恢复后会开启新的**连续段**。每段单独导出为一条训练轨迹，回放时也按段选择。

## Raw 录制

| 文件 | 内容 |
| --- | --- |
| `data.h5` | 实测关节、动作目标、触觉、对齐到彩色相机的深度图、时间和分段信息。人工示教还包含 VR 原始输入 |
| `rgb.mp4` | 与 HDF5 控制行对应的彩色图像 |
| `hoi.h5` | 可选的[物体跟踪标注](object_reconstruction.md)，由离线标注脚本生成 |

[录制器](../dexmani_real/data/recorder.py)把一次观测和随后提交的动作放在同一行。**完整提交**表示机械臂目标已发布、手部写入已收到 SDK 回执。机器人是否到达目标要看后续实测反馈。

| 来源 | 哪些行进入 Raw |
| --- | --- |
| [VR 示教](hand_retargeting.md) | 完整提交的臂手目标及对应观测 |
| [策略评估](policy_deployment.md) | 启用 `--record-raw` 后，从每段首次完整提交起记录。段内等待预测时可以只有观测，两组动作目标均为 NaN |
| [DAgger](dagger.md) | 仅人工接管期间完整提交的目标及对应观测。策略动作与交接保持不作为示范 |

在 `data.h5` 中，`arm_qpos` 和 `hand_qpos` 是实测状态，`action_arm_joint_target` 和 `action_hand_joint_target` 是目标。`timing/rows` 保存观测、设备来源、臂目标发布和手部回执的主机单调时间，单位为纳秒。各设备独立采样，同一行的来源时刻可能不同。`timing/segment_starts` 给出每段起始行号。

策略评估时，Raw 保存的 RGB-D 与模型使用的点云可能来自不同帧。核对视觉输入时请区分[场景点云和物体点云的来源](policy_deployment.md#视觉输入与中断)。

若臂手只完成部分提交或手部回执丢失，查看录制目录旁的 `episode_*.submission-failures.json`。其中的请求动作不能用作训练标签。

## 导出训练数据

先按策略需要选择字段。输入可以是单条 Raw，也可以是直接包含 `episode_*` 的任务或会话目录。输出路径必须尚不存在。

```bash
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state action --output datasets/my_task.zarr
```

关节和末端位姿字段都无需相机外参。下例加入场景点云 `point_cloud`，需要 Raw 带有相机外参，默认去桌面还需要桌面标定。使用与部署一致的[实验配置](../README.md#一份实验配置)，确保点云裁剪范围和采样点数一致。

```bash
python scripts/export_zarr.py episodes/my_task --config experiment.py \
  --fields joint_state point_cloud action_ee --output datasets/my_task_pc.zarr
```

同一数据集内的任务名和控制周期须一致。省略 `--fields` 时默认导出全部字段，若任一所选 Raw 缺少 `hoi.h5` 则自动略去 `object_pointcloud`。可用 `--exclude episode_001` 按目录名排除录制。

### 字段与单位

下表为 Zarr 中 `data/` 下各字段的**单行形状**。关节角用弧度，三维位置用米。臂手关节向量按 xArm7 的 7 个关节、XHand 的 12 个 [SDK 关节](../dexmani_real/robot/model.py)排列。末端位姿由 XYZ 和旋转矩阵前两列依次拼接而成。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` | 9 | 由实测臂关节做正运动学得到的基座系末端位姿 |
| `action_ee` | 21 | 由已提交臂目标算出的末端位姿，加上 12 个手部目标 |
| `fingertip_xyz` | 5 × 3 | 由实测臂手关节经正运动学得到的基座系指尖位置，从拇指到小指 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴值，按当次偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘以根属性 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 场景点云，基座系 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 由实测臂手关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有任务物体共用 1024 点，按模板点序排列的基座系 XYZ |

注意[相机变换方向](../dexmani_real/geometry/camera.py)。Raw 的 `camera_T_xarm_base_from_color` 将彩色相机坐标变到基座系，训练字段 `camera_extrinsic` 使用其逆变换的前三行。

### 核对训练集

- **动作标签**要求每段首行有完整提交。段内没有新动作的行沿用本段最近一次提交的目标。`meta/episode_ends` 记录每段结束时的累计行数，例如 `[20, 35]` 表示两条轨迹，分别有 20 行和 15 行。
- **样本范围**由所选字段决定。缺少必要数据或所选特征含无效值时，[导出器](../dexmani_real/data/export.py)会排除整份 Raw。做对照实验先查根属性 `rejected_episodes`，再用 `source_episodes` 和 `source_row_ranges` 核对各组使用的录制和行区间。
- **触觉数据**按指尖记录，失效值在 Raw 中记为 NaN。导出触觉需要校准记录。核对 `source_tactile_calibration` 中的 `calibrated` 和 `bias_applied`，区分最近校准结果和实际偏置处理。

### 交给策略训练

在 [dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy) 中将 `zarr_path` 指向导出的目录，`task_name` 与 Zarr 同名属性保持一致。关节策略用 `action_key=action`，末端策略用 `action_key=action_ee`。选定的观测和动作字段都要包含在导出的数据中。

训练窗口在单个连续段内采样。划分训练集和验证集时，配套项目按 `source_episodes` 分组，同一份 Raw 的各段始终归入同一组。训练完成后，用实验目录或 `checkpoints/latest.pt` [部署策略](policy_deployment.md)。

## 检查与真机回放

先离线查看元数据、字段和连续段。去掉 `--info` 可在 Rerun 中查看轨迹。`--no-hoi` 跳过物体标注，`--no-point-cloud` 关闭相机场景点云。

```bash
python scripts/visualize_episode.py /path/to/episode_001 --info
```

**下条命令会连接真机并执行动作。** 回放直接读取 Raw，多段录制必须用 `--segment` 选段，编号从 0 开始。所选段的每一行都要有完整、限位内的臂手目标。先将机器人置于所选段起点附近，任一关节与首行目标相差超过 10° 时程序会拒绝开始。

```bash
python scripts/replay_episode.py /path/to/episode_001 --segment 0
```

[回放](../dexmani_real/replay/run.py)按录制的标称频率发送绝对关节目标。按 **S** 或 **Q** 停止退出，**Esc** 请求急停。正常完成并停稳后可按 **H** 回位退出。
