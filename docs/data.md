# 从 Raw 录制到 Zarr 训练集

**一轮实验最多保存一份 Raw，一份 Raw 可以导出多条轨迹。** 暂停跟随、跳过控制周期或重新接管可能使录制分段。每个连续段独立回放、独立生成训练窗口。

## Raw 录制

[VR 示教](hand_retargeting.md)默认写入 `episodes/<任务名>/episode_*`。[策略评估](policy_deployment.md)和 [DAgger](dagger.md) 的录制位于对应会话目录。

| 文件 | 内容 |
| --- | --- |
| `data.h5` | 臂手实测状态与目标、触觉、对齐到彩色图的深度、各路时间与分段信息。人工示教还保存 VR 腕姿和手部关键点 |
| `rgb.mp4` | 与录制行对应的彩色图像 |
| `hoi.h5` | 可选的[物体位姿标注](object_reconstruction.md#标注与导出)，使用物体点云时需要 |

[录制器](../dexmani_real/data/recorder.py)将观测与随后提交的目标配对。`arm_qpos` 和 `hand_qpos` 是实测关节角，`action_arm_joint_target` 和 `action_hand_joint_target` 是提交目标。**完整提交**表示臂目标已发布给控制进程，手目标已取得与本次请求匹配的 SDK 写入回执。是否到位需要查看后续实测反馈。

| 来源 | 哪些行进入 Raw |
| --- | --- |
| VR 示教 | 完整提交的臂手目标及对应观测 |
| 策略评估 | 启用 `--record-raw` 后，每段从首次完整提交开始。等待预测时可以只记录观测，两组目标均为 NaN |
| DAgger | 仅人工控制期间完整提交的目标及对应观测 |

各设备独立采样，同一行的观测可能来自不同时刻。`timing/rows` 用主机单调时钟记录各路来源、观测与提交时间，单位为纳秒。`timing/segment_starts` 给出各段起始行号。

**旧录制的适用范围**　当前 [Raw 格式](../dexmani_real/data/schema.py)要求时间表包含臂目标发布时间 `action_arm_publish_ns` 和手部回执时间 `action_hand_sdk_reply_ns`。缺少这两列的旧录制无法直接检查、导出或回放。观测时间不能代替提交时间。

## 检查与真机回放

将 `episode` 换成采集时输出的目录。`--info` 离线列出字段与连续段，去掉该选项可在 Rerun 中对照图像、实测轨迹、目标和触觉。只检查原始录制时可加 `--no-hoi` 跳过物体标注。

```bash
episode=episodes/pick_apple/episode_YYYYMMDD_HHMMSS
python scripts/visualize_episode.py "$episode" --info
```

例如，`arm+hand timestamps 3/8` 表示 8 行中有 3 行同时记录了臂目标发布时间和手部回执时间。导出动作标签时，段首必须有完整提交，段内等候新动作的行沿用本段最近一次完整提交的目标。真机回放要求每行都有完整且在限位内的目标，因此这段不能回放。

### 真机回放

**检查通过后会立即驱动真机，无需按 B。** 确认工作空间安全并核对起始姿态。段编号从 0 开始，多段录制必须指定 `--segment`。若任一关节的实测角度与首行目标相差超过 10°，程序拒绝开始。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

[回放程序](../dexmani_real/experiments/replay.py)按录制的标称频率逐行发送绝对关节目标，实际运动和耗时可能与原示教不同。**S** 或 **Q** 停止退出，**Esc** 请求急停。正常结束并停稳后可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录。输出路径必须尚不存在。以下以 DP3 关节策略为例，生成基座系场景点云需要录制中的相机外参，默认去桌面还需要[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --output datasets/pick_apple.zarr
```

根据模型输入和动作表示选择 `--preset` 或 `--fields`，两者互斥。

| 用途 | 选项 | 导出内容 |
| --- | --- | --- |
| DP3 关节策略 | `--preset dp3`（默认） | `joint_state point_cloud action` |
| FlowMatch 关节策略 | `--preset flowmatch` | 在 DP3 字段上增加 `rgb camera_intrinsic camera_extrinsic` |
| 全模态检查 | `--preset all` | 下表全部字段，需触觉和有效物体标注 |
| 自定义实验 | `--fields joint_state action` 等 | 只生成指定字段。此例无需相机、点云或触觉 |

本项目导出两种动作标签。DP3 可使用关节目标 `action` 或末端目标 `action_ee`，FlowMatch 和 [CordViP](object_reconstruction.md#训练-cordvip) 使用 `action`。比较两种动作表示时，可以一次导出两种标签，训练 DP3 时切换 `action_key`，保证两组使用相同轨迹。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state point_cloud action action_ee \
  --output datasets/pick_apple_actions.zarr
```

### 核对训练集

- **轨迹与来源**　`meta/episode_ends` 保存累计行数。两段分别有 20 行和 15 行时，结果为 `[20, 35]`。根属性 `source_episodes` 和 `source_row_ranges` 给出每段的来源 ID 和原始行区间。
- **示范质量**　检查 `source_metadata` 中的采集类型、结束原因、截断情况与提交故障记录。策略试跑和故障前已保存的片段也可能入选。用 `--exclude` 加完整来源 ID 排除指定录制。训练触觉策略时还要核对 `source_tactile_calibration` 中的偏置与校准条件。
- **筛选结果**　同一数据集要求任务名和控制周期一致。所选字段缺失或数据不兼容时，[导出器](../dexmani_real/data/export.py)会拒收整份 Raw。`rejected_episodes` 记录拒收原因，`excluded_episodes` 记录主动排除的来源。全部被拒时不会生成训练集。

### 训练 DP3

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练环境中，从 DexMani Real 根目录执行。`task_name` 与录制任务名一致。DP3 默认丢弃最后一个不完整的批次，少量示教试训时应将 `dataloader.batch_size` 设为不超过训练窗口数的值。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr" action_key=action
```

训练 DP3 末端策略时，将路径换成上面的 `pick_apple_actions.zarr`，并设置 `action_key=action_ee`。训练完成后，用实验目录或 `checkpoints/latest.pt` [部署策略](policy_deployment.md)。

### 训练 FlowMatch

默认关节配方还需要 RGB、相机内外参和 DINOv2-Small 权重。两个仓库并列时，在 DexMani Policy 根目录运行一次 `bash scripts/utils/download_pretrained.sh dinov2`。回到 DexMani Real 根目录，分别在导出环境和训练环境运行以下命令。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple_rgb.zarr

python -m dexmani_policy.train --config-name=flowmatch \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_rgb.zarr" action_key=action \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov2-small"
```

若要比较 DP3 和 FlowMatch 关节策略，可以让两者共用这份训练集，并[固定验证来源](dagger.md#汇总多轮纠正)。

## 字段与单位

下表为 Zarr 中 `data/` 各字段的单行形状。**关节角用弧度，位置用米。** 臂手向量先排 xArm7 的 7 个关节，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 `custom_eef_link`，[位姿编码](../dexmani_real/geometry/pose.py)依次拼接基座系 XYZ、旋转矩阵第一列和第二列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 最近一次完整提交的绝对关节目标 |
| `eef_pose` | 9 | 实测臂关节角经正运动学得到的末端位姿 |
| `action_ee` | 21 | 臂目标经正运动学得到的末端位姿，拼接 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘以 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测臂手关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 按模板点序排列的基座系 XYZ，所有任务物体合计 1024 点 |

[相机外参](../dexmani_real/geometry/camera.py)在两种格式中的方向相反。Raw 的 `meta` 属性 `camera_T_xarm_base_from_color` 将彩色相机坐标变到基座系，Zarr 的 `camera_extrinsic` 取其逆变换的前三行。
