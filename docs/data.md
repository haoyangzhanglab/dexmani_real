# 从 Raw 录制到训练与开环评估

Raw 按轮保存原始录制，Zarr 按连续段组织训练数据。暂停跟随、跳过控制周期或重新接管都可能使一份 Raw 分成多段。**回放和训练窗口不能跨段，划分训练集和验证集时按整份 Raw 分组。**

## Raw 录制

[VR 示教](hand_retargeting.md)默认保存在 `episodes/<任务名>/episode_*`。[策略评估](policy_deployment.md)和 [DAgger](dagger.md) 的录制保存在各自的会话目录中。检查和导出都使用已发布的 `episode_*` 目录。

| 文件 | 内容 |
| --- | --- |
| `data.h5` | 臂手实测状态与目标、触觉、对齐到彩色图的深度、各路时间与分段信息。人工示教还保存 VR 腕姿和手部关键点 |
| `rgb.mp4` | 与录制行对应的彩色图像 |
| `hoi.h5` | 可选的[物体位姿标注](object_reconstruction.md#标注与导出)，使用物体点云时需要 |

[录制器](../dexmani_real/runtime/record.py)将观测与随后提交的目标配对。`arm_qpos` 和 `hand_qpos` 是实测关节角，`action_arm_joint_target` 和 `action_hand_joint_target` 是提交目标。**完整提交**表示臂目标已发布给控制进程，手目标已取得与本次请求匹配的 SDK 写入回执。是否到位需要查看后续实测反馈。

| 采集来源 `collection_source` | 哪些行进入 Raw | 建议用途 |
| --- | --- | --- |
| `teleop` | VR 示教中完整提交的臂手目标及对应观测 | 初始示教训练 |
| `dagger_intervention` | 仅人工控制期间完整提交的目标及对应观测 | 追加人工纠正 |
| `policy_rollout` | 启用 `--record-raw` 后，每段从首次完整提交开始。等待预测时只记录观测，两组目标均为 NaN | 策略分析，单独存放 |

同一行的传感器数据可能来自不同时刻。[时间表](../dexmani_real/storage/schema.py) `timing/rows` 分别记录各路来源时间、观测时间、臂目标发布时间和手部回执时间，采用主机单调时钟，单位为纳秒。`timing/segment_starts` 记录每段的起始行号。

## 检查与真机回放

下面两条查看命令均离线运行。将 `episode` 换成实际录制目录，先用 `--info` 打印摘要，再用 Rerun 查看前 60 行。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

1. 核对来源、结束原因、各段提交数和物体标注覆盖。若录制被截断或出现部分提交，检查 `recording_truncated_reason` 和同级的 `episode_*.submission-failures.json`。丢弃录制也会保留已生成的故障报告。
2. 在 Arm 和 Hand 页按关节名对照目标与实测角。目标曲线分别使用臂目标发布时间和手部 SDK 回执时间。只看原始录制时可加 `--no-hoi` 跳过物体标注。

例如，`完整提交 3/8` 表示 8 行中只有 3 行发生了完整提交。导出动作标签时，段首须有完整提交，后续等待行沿用本段最近一次完整提交的目标。只要满足段首条件，就能为这 8 行生成动作标签。该段缺少逐行提交，无法在真机回放。

### 真机回放

**启动检查通过后会立即驱动真机，无需按 B。** 先确认工作空间安全和起始姿态。回放前检查以下三项。

1. 段号从 0 开始，多段录制必须用 `--segment` 选取一段。
2. 段内每行都有完整提交，且臂手目标都在关节限位内。
3. 各关节的实测角度与首行目标相差不超过 10°。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

[回放程序](../dexmani_real/teleop/replay.py)按录制的标称控制频率逐行发送绝对关节目标，实际运动和耗时可能与示教不同。**S** 或 **Q** 停止退出，**Esc** 请求急停。正常结束并停稳后可按 **H** 回位退出。

## 导出训练数据

[导出器](../dexmani_real/dataprocess/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录。输出路径必须尚不存在。**导出器不会按采集来源或结束原因筛选示教。** 以下示例假定目录中只有审核过的人工示教。生成场景点云需要相机外参，默认去桌面还需要[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple.zarr
```

| 用途 | 选项 | 导出内容 |
| --- | --- | --- |
| DP3 关节策略 | `--preset dp3`（默认） | `joint_state point_cloud action` |
| FlowMatch 或与 DP3 共用 | `--preset flowmatch` | 在 DP3 字段上增加 `rgb camera_intrinsic camera_extrinsic` |
| 全模态检查 | `--preset all` | 全部[训练字段](#字段与单位)，需触觉和有效物体标注 |
| 自定义实验 | `--fields joint_state action` 等 | 只生成指定字段。此例仅导出实测关节角和提交目标 |

`--preset` 与 `--fields` 互斥。比较 DP3 的关节和末端动作表示时，一次导出两种标签，训练时切换 `action_key`，两组使用相同轨迹。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state point_cloud action action_ee \
  --output datasets/pick_apple_actions.zarr
```

### 核对训练集

| 核对项 | Zarr 中的依据 |
| --- | --- |
| 段边界 | `meta/episode_ends` 存累计行数。两段各 20、15 行时为 `[20, 35]` |
| 原始示教 | 根属性 `source_episodes`、`source_row_ranges` 分别给出每段的来源 ID 和原始行区间 `[start, stop)` |
| 动作标签 | 导出动作时，`meta/action_submitted` 为真表示新提交，为假表示沿用本段上一目标 |
| 录制质量 | `source_metadata` 中的来源、结束原因、截断、提交故障报告标记和完整提交次数 `complete_submissions`。触觉实验另查 `source_tactile_calibration` |

同一数据集要求任务名和控制周期一致。默认按整份 Raw 拒收不合格数据，`rejected_episodes` 列出来源和原因，`excluded_episodes` 列出主动排除的来源。读写或特征计算失败会中止导出。

[固定示教来源](dagger.md#跨轮固定验证集)时，可重复指定 `--include` 或 `--exclude`，两者互斥。使用 `--include` 时，任一指定来源缺失或不合格都会中止导出。

## 共用数据集训练 DP3 和 FlowMatch

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练环境中，从 DexMani Real 根目录执行。FlowMatch 需要 DINOv2-Small 权重。两个仓库并列时，可先在 DexMani Policy 根目录运行一次 `bash scripts/utils/download_pretrained.sh dinov2`。

下面用 Bash 让两个模型读取同一份 Zarr、使用相同关节标签并留出同一份 Raw。需要至少两份 Raw。仅有一份时可用 `dataset.val_episodes=0` 试训。两个默认配方都丢弃末尾不完整的批次，小数据试训时将 `dataloader.batch_size` 调到不超过训练窗口数。

```bash
data=(task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr"
      action_key=action dataset.seed=42 dataset.val_episodes=1)
python -m dexmani_policy.train --config-name=dp3 "${data[@]}"
python -m dexmani_policy.train --config-name=flowmatch "${data[@]}" \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov2-small"
```

- **对照条件**　两种配方的观测、编码器和归一化有差异。FlowMatch 默认对关节状态加噪声，DP3 默认关闭增强。核对增强前的共享输入时，在 FlowMatch 命令中加 `dataset.augmentation_cfg=null`。
- **动作表示**　训练 DP3 末端策略时，改用 `pick_apple_actions.zarr` 并设置 `action_key=action_ee`。FlowMatch 和 [CordViP](object_reconstruction.md#训练-cordvip) 使用 `action`。
- **评估方式**　`dataset.val_episodes` 仅留出数据，训练入口不会自动计算验证指标。可用检查点做下方的开环对照或[真机评估](policy_deployment.md)。

## 读取开环对照窗口

以下示例使用[单独导出的验证集](dagger.md#跨轮固定验证集)。将路径和来源 ID 换成本次实验的实际值。对关节策略，按关节统计每个窗口**首步预测与该行提交目标**的平均绝对误差，单位为弧度。跳过沿用目标的行。只取首步可避免重叠窗口对同一行重复计数。

```python
import numpy as np
from dexmani_policy.deployment import load_policy
from dexmani_real.dataprocess.action_windows import iter_action_windows

policy = load_policy("/path/to/checkpoints/latest.pt", device="cpu", seed=0)
errors = []
try:
    windows = iter_action_windows(
        "datasets/pick_apple_val.zarr", policy.info, source_id="episode_20261209_100000"
    )
    for window in windows:
        if window.submitted[0]:
            prediction = policy.predict(window.observation)
            errors.append(np.abs(prediction[0] - window.targets[0]))
finally:
    policy.close()

print("参与统计的窗口数", len(errors))
if errors:
    print("逐关节 MAE (rad)", np.mean(errors, axis=0))
```

[窗口读取器](../dexmani_real/dataprocess/action_windows.py)按检查点选择字段和时间窗口，不做训练增强。RGB 预处理和归一化由策略完成。`segment` 是 Zarr 段号，`source_row` 是最后一帧观测和首个标签在 Raw 中的行号。段首历史不足时重复首帧，段尾只返回真实标签。默认 DP3 下，连续 12 行有 5 个窗口，依次含 12、11、10、9、8 个有效标签。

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
