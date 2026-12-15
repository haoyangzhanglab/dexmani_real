# 从 Raw 录制到 Zarr 训练集

**一轮实验最多保存一份 Raw，一份 Raw 可以导出多条轨迹。** 暂停跟随、跳过控制周期或再次接管时，录制会分段。训练窗口不会跨过中断点，回放也按段选择。

## Raw 录制

在 `episode_*` 目录中，`data.h5` 保存关节反馈、动作目标、触觉、深度和时间信息，`rgb.mp4` 保存彩色图。深度已对齐到彩色图。人工示教还包含 VR 腕姿与手部关键点。[物体标注](object_reconstruction.md#标注与导出)另存为 `hoi.h5`。

[录制器](../dexmani_real/data/recorder.py)将本次观测与随后提交的目标配对。**完整提交**表示臂目标已发布给控制进程，手部写入已收到 SDK 回执。机器人是否到位需要查看后续实测反馈。

| 数据来源 | 录制范围 |
| --- | --- |
| [VR 示教](hand_retargeting.md) | 完整提交的臂手目标及对应观测 |
| [策略评估](policy_deployment.md) | 启用 `--record-raw` 后，每段从首次完整提交开始。段内等待预测时可只有观测，两组目标均为 NaN |
| [DAgger](dagger.md) | 仅录制人工控制期间完整提交的目标及对应观测 |

`arm_qpos` 和 `hand_qpos` 记录实测值，`action_arm_joint_target` 和 `action_hand_joint_target` 记录提交目标。部分提交或缺少回执的请求不能用作动作标签。

各设备独立采样，同一行的观测可能来自不同时刻。`timing/rows` 以主机单调时钟记录各路来源、观测和提交时间，单位为纳秒。`timing/segment_starts` 给出每段的起始行号。完整定义见 [Raw 数据格式](../dexmani_real/data/schema.py)。

## 检查与真机回放

将 `episode` 换成采集时打印的目录。`--info` 离线列出字段和连续段。去掉该参数可在 Rerun 中对照图像、实测轨迹、目标和触觉。

```bash
episode=episodes/pick_apple/episode_YYYYMMDD_HHMMSS
python scripts/visualize_episode.py "$episode" --info
```

例如，`arm+hand timestamps 3/8` 表示 8 行中有 3 行同时记录了臂目标发布时间和手部回执时间。

- **导出动作标签**要求段首有完整提交。段内没有新提交的行沿用本段最近一次提交的目标。
- **真机回放**要求每行都有完整且在限位内的目标。上例缺少 5 行提交，因此不能回放。

### 真机回放

**检查通过后会立即驱动真机，无需按 B。** 先确认工作空间安全，并选择可回放的连续段。段编号从 0 开始，多段录制必须指定 `--segment`。若任一关节的实测角度与首行目标相差超过 10°，程序拒绝开始。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

[回放程序](../dexmani_real/experiments/replay.py)按录制的标称频率逐行发送绝对关节目标。**S** 或 **Q** 停止退出，**Esc** 请求急停。正常结束并停稳后可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录。用 `--fields` 选择观测和动作，用 `--output` 指定新的输出路径。下例为 DP3 末端策略导出场景点云，Raw 需包含相机外参，默认去桌面还需[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state point_cloud action_ee --output datasets/pick_apple.zarr
```

只需要关节状态和关节目标时，使用 `--fields joint_state action`。省略 `--fields` 会选择全部字段，若任一所选 Raw 缺少 `hoi.h5`，默认跳过 `object_pointcloud`。

### 核对训练集

- **轨迹边界**　`meta/episode_ends` 保存累计行数。例如两段分别有 20 行和 15 行，导出结果为 `[20, 35]`。根属性 `source_episodes` 和 `source_row_ranges` 标明每段的 Raw 目录和原始行区间。
- **样本范围**　同一数据集内的任务名和控制周期须一致。所选字段缺失或无效时，[导出器](../dexmani_real/data/export.py)会排除整份 Raw。比较实验前检查 `rejected_episodes`，也可用 `--exclude` 按目录名排除录制。
- **触觉条件**　导出触觉时查看 `source_tactile_calibration`，分别核对复校结果与实际偏置应用情况。不同条件的录制可能同时入选。

### 训练 DP3

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练环境中运行以下命令，`task_name` 与数据集中的任务名保持一致。划分训练集和验证集时，来自同一份 Raw 的连续段会分到同一集合。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr" action_key=action_ee
```

改用 DP3 关节策略时，保留 `joint_state` 和 `point_cloud`，把导出的 `action_ee` 和训练时的 `action_key` 同时改为 `action`。训练完成后，用实验目录或 `checkpoints/latest.pt` [部署策略](policy_deployment.md)。

## 字段与单位

下表为 Zarr 中 `data/` 各字段的单行形状。**关节角用弧度，位置用米。** 臂手向量先排 xArm7 的 7 个关节，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 `custom_eef_link`，[位姿编码](../dexmani_real/geometry/pose.py)依次拼接基座系 XYZ、旋转矩阵第一列和第二列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 最近一次完整提交的绝对关节目标 |
| `eef_pose` | 9 | 实测臂关节角经正运动学得到的末端位姿 |
| `action_ee` | 21 | 对已提交的臂目标做正运动学，拼接末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘以 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测臂手关节和手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 按模板点序排列的基座系 XYZ，所有任务物体合计 1024 点 |

[相机外参](../dexmani_real/geometry/camera.py)在两种格式中的方向相反。Raw 的 `camera_T_xarm_base_from_color` 将彩色相机坐标变到基座系，Zarr 的 `camera_extrinsic` 取其逆变换的前三行。
