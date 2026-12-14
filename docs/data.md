# 从 Raw 录制到训练轨迹

一次会话可以运行多轮。每轮最多保存一份 **Raw 录制**。跟踪暂停、跳过控制周期或重新接管都可能使一轮录制分成多个**连续段**。每段独立导出为一条 Zarr 训练轨迹，真机回放也按段选择。

## Raw 录制

`episode_*` 目录中的 `data.h5` 保存关节状态、提交目标、触觉、对齐到彩色图的深度图和时间信息。`rgb.mp4` 保存对应的彩色图像。人工示教还保存 VR 腕姿和手部关键点。可选的 `hoi.h5` 由[物体标注流程](object_reconstruction.md#标注与导出)生成。

[录制器](../dexmani_real/runtime/recorder.py)将本次观测与随后提交的目标配对。**完整提交**表示机械臂目标已发布给控制进程，手部写入已收到 SDK 回执。判断机器人是否到位，要看后续的实测反馈。

| 来源 | 录制范围 |
| --- | --- |
| [VR 示教](hand_retargeting.md) | 记录完整提交的臂手目标及对应观测 |
| [策略评估](policy_deployment.md) | 启用 `--record-raw` 后，每段从首次完整提交开始。段内等待预测时可以只有观测，两组目标均为 NaN |
| [DAgger](dagger.md) | 只记录人工控制期间完整提交的目标及对应观测。重新接管会另起一段 |

`arm_qpos` 和 `hand_qpos` 是实测关节角，`action_arm_joint_target` 和 `action_hand_joint_target` 是提交目标。部分提交或回执缺失时，可在录制目录旁的 `episode_*.submission-failures.json` 查找请求记录。不要将这些请求用作动作标签。

各设备独立采样，同一行的观测可能来自不同时间。`timing/rows` 按主机单调时钟记录各来源、观测和提交时间，单位为纳秒。`timing/segment_starts` 记录每段的起始行号。完整字段见 [Raw 定义](../dexmani_real/data/schema.py)。

## 检查与真机回放

### 离线检查

将路径换成采集结束时打印的录制目录。`--info` 列出连续段和数据字段，去掉它即可在 [Rerun](../dexmani_real/visualization/episode.py) 中对照图像、关节目标、实测轨迹和触觉。

```bash
python scripts/visualize_episode.py /path/to/episode_dir --info
```

例如，`Segment 0: rows [0, 20), arm+hand timestamps 18/20` 表示首段共 20 行，其中 18 行同时有臂目标发布时间和手部回执时间。两种用途对缺失动作的处理不同。

- **导出动作标签**时，每段首行必须有完整提交。段内无新提交的行沿用本段最近一次提交的目标。
- **回放**要求每行都有完整且在限位内的目标。上例缺少两行提交，不能回放该段。

### 真机回放

**下列命令会连接真机，检查通过后直接回放，无需按 B。** 先确认工作空间安全，将臂手置于所选段起点附近。任一关节与首行目标相差超过 10° 时，程序拒绝开始。段编号从 0 开始，多段录制必须指定 `--segment`。

```bash
python scripts/replay_episode.py /path/to/episode_dir --segment 0
```

[回放程序](../dexmani_real/runtime/replay.py)直接读取 Raw，按录制的标称频率逐行发送绝对关节目标。**S** 或 **Q** 停止退出，**Esc** 请求急停。正常完成并停稳后可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录。用 `--fields` 指定训练所需的观测和动作，输出到尚不存在的路径。最简单的关节示教只需以下两个字段。

```bash
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state action --output datasets/my_task.zarr
```

下面为末端策略加入场景点云。Raw 需包含采集时的相机外参，默认去桌面还需要桌面标定。导出和部署应使用一致的[点云配置](../dexmani_real/config/perception.py)。

```bash
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state point_cloud action_ee --output datasets/my_task_pc.zarr
```

省略 `--fields` 时默认导出全部字段。若任一选中的 Raw 缺少 `hoi.h5`，默认列表会略去 `object_pointcloud`。只需要关节或末端数据时，显式选择字段即可避免依赖相机标定和触觉数据。

### 字段与单位

下表列出 Zarr 中 `data/` 各字段的单行形状。关节角用弧度，三维位置用米。关节向量先排 xArm7 的 7 个关节，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 URDF 中的 `custom_eef_link`，位姿按 XYZ、旋转矩阵第一列、第二列依次拼接。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` | 9 | 由实测臂关节角经正运动学得到的基座系末端位姿 |
| `action_ee` | 21 | 由已提交的臂关节目标计算的末端位姿，加上 12 个手部目标 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘以 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 场景点云，基座系 XYZ 与归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测臂手关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 按模板点序排列的基座系 XYZ，所有任务物体共用 1024 点 |

注意[外参方向](../dexmani_real/geometry/camera.py)。Raw 的 `camera_T_xarm_base_from_color` 将彩色相机坐标变到基座系。训练字段 `camera_extrinsic` 取其逆变换的前三行。

### 核对训练集

- **轨迹边界**由 `meta/episode_ends` 的累计行数给出。用根属性 `source_episodes` 和 `source_row_ranges` 将每条轨迹对应回 Raw 目录及行区间。
- **样本范围**取决于所选字段。同一数据集的任务名和控制周期须一致。缺少必要数据或所选特征无效时，[导出器](../dexmani_real/data/export.py)会排除整份 Raw。对比实验前核对 `rejected_episodes`，也可用 `--exclude` 按目录名主动排除录制。
- **触觉条件**见 `source_tactile_calibration`。`calibrated` 记录复校结果，`bias_applied` 记录是否实际应用偏置。不同校准条件的录制可能同时入选。

### 交给策略训练

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的训练环境中，将 `zarr_path` 指向导出的数据集，`task_name` 与数据集同名属性保持一致。例如，用上面的场景点云训练 DP3 末端策略。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=my_task zarr_path=/path/to/datasets/my_task_pc.zarr action_key=action_ee
```

若改用 DP3 关节策略，应同时导出 `joint_state`、`point_cloud` 和 `action`，训练时设置 `action_key=action`。

配套项目在单个连续段内采样训练窗口，划分训练集和验证集时按 `source_episodes` 分组，避免同一份 Raw 跨集合。训练后使用实验目录或 `checkpoints/latest.pt` [部署策略](policy_deployment.md)。
