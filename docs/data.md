# 从 Raw 录制到训练与开环评估

一轮实验最多生成一份 Raw，一份 Raw 可包含多个连续段。导出时，每个连续段对应一个 Zarr episode。**采样训练窗口时不能跨段，划分训练集和验证集时不能拆分同一份 Raw。**

## Raw 录制

[VR 示教](hand_retargeting.md)默认保存在 `episodes/<任务名>/episode_*`。[策略评估](policy_deployment.md)与 [DAgger](dagger.md) 的录制保存在 `session_*/episode_*`。

| 文件 | 内容 |
| --- | --- |
| `data.h5` | 臂手实测状态、提交目标、触觉、对齐到彩色图的深度和时间表。人工示教还含 VR 腕姿与关键点 |
| `rgb.mp4` | 按录制行排列的彩色图像 |
| `hoi.h5` | 可选的[物体位姿标注](object_reconstruction.md#标注与导出)，导出 `object_pointcloud` 时需要 |

控制循环先读取观测，再下发本拍目标。[录制器](../dexmani_real/runtime/record.py)把观测和提交结果配成一行。**完整提交**表示臂目标已发布给控制进程，手目标已在期限内获得对应的 SDK 写入确认，且本次提交通过了最终运行状态检查。实际运动看后续的 `arm_qpos` 和 `hand_qpos`。

| 采集来源 `collection_source` | 写入哪些行 | 用途 |
| --- | --- | --- |
| `teleop` | VR 示教中完整提交的动作及对应观测 | 基础示教 |
| `dagger_intervention` | 仅人工接管期间完整提交的动作及对应观测 | 追加纠正 |
| `policy_rollout` | 自主评估启用 `--record-raw` 后，每段从首次完整提交开始。段内等待预测时可只写观测，目标为 NaN | 单独分析自主轨迹 |

同一行的各路观测可能来自不同时刻。[时间表](../dexmani_real/storage/schema.py) `timing/rows` 保留各自的来源时间、控制拍起点、观测读取完成时间、臂目标发布时间和手部回执时间，单位为主机单调时钟纳秒。`timing/segment_starts` 给出每段的首行。

## 检查与真机回放

将 `episode` 换成实际录制目录。先离线查看来源、结束原因、分段和标注覆盖，再用 Rerun 对照目标与实测轨迹。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

例如，某段自主轨迹显示 `完整提交 18/24`，表示 24 行中有 18 行提交了新目标。**导出动作标签**要求段首有完整提交，后续等待行沿用本段最近一次完整提交的目标。**真机回放**要求逐行完整提交，因此不能回放这一段。

遇到截断或提交故障，核对 `recording_truncated_reason` 和录制目录旁的 `episode_*.submission-failures.json`。导出前人工筛选示教，避免将自主动作或故障片段混入训练集。

### 真机回放

**[回放程序](../dexmani_real/teleop/replay.py)检查通过后立即驱动真机，无需按 B。** 先完成[现场检查](../README.md#标定与真机准备)，选择逐行完整提交的连续段。确认目标都在关节限位内，当前各关节实测角与首行目标相差不超过 10°。段号从 0 开始，多段录制必须选定一段。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

程序按录制的标称控制频率发送绝对关节目标，实际耗时和运动可能与示教不同。**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后可按 **H** 回位退出。

## 导出训练数据

[导出器](../dexmani_real/dataprocess/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录。示例假定目录中只有已审核的示教。任务名和控制周期应一致，输出路径需尚不存在。生成场景点云需要采集时的相机外参，默认去桌面还需[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple.zarr
```

| 选择一种导出方式 | 字段及用途 |
| --- | --- |
| `--preset dp3`（默认） | `joint_state point_cloud action` |
| `--preset flowmatch` | 在 DP3 字段上增加 `rgb camera_intrinsic camera_extrinsic`，两种策略可共用 |
| `--preset all` | 全部[训练字段](#字段与单位)，需有效触觉和物体标注 |
| `--fields joint_state action` | 仅实测关节与动作。可按实验需求自选字段，如 [CordViP](object_reconstruction.md#标注与导出) 的手物点云 |

比较 DP3 关节与末端动作时，在同一数据集内生成两种标签，训练时切换 `action_key`。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state point_cloud action action_ee \
  --output datasets/pick_apple_actions.zarr
```

### 核对训练集

| 关注点 | 查看 Zarr |
| --- | --- |
| 哪些来源入选 | 根属性 `source_metadata` 包含来源、结束原因和截断信息。`rejected_episodes` 为不合格的 Raw，`excluded_episodes` 为主动排除的 Raw |
| 每段对应哪些行 | `source_episodes` 和 `source_row_ranges` 对应来源 ID 和原始行区间 `[start, stop)`。`meta/episode_ends` 是各段累计行数 |
| 哪些动作是新提交 | 导出动作时，`meta/action_submitted` 为真表示本行提交了新目标，为假表示沿用上一目标 |

默认按整份 Raw 拒收不合格输入。`--include` 或 `--exclude` 可重复指定来源 ID，两者互斥。用 `--include` 明确指定的来源缺失或不合格时，导出中止。

## 共用数据集训练 DP3 和 FlowMatch

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练环境中，从本仓库根目录运行。FlowMatch 需要 DINOv2-Small 权重，两仓库并列时可先在 DexMani Policy 根目录执行 `bash scripts/utils/download_pretrained.sh dinov2`。

下面的 Bash 示例让两种策略读取相同的示教和关节标签，按来源 ID 留出同一份 Raw。将 `val` 改为实际目录名，至少另留一份示教用于训练。

```bash
val=episode_20261209_100000
data=(task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr" action_key=action
      dataset.val_episodes=0 "dataset.val_source_episodes=[$val]")
python -m dexmani_policy.train --config-name=dp3 "${data[@]}"
python -m dexmani_policy.train --config-name=flowmatch "${data[@]}" \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov2-small"
```

- **小规模试训**　只有一份示教时去掉 `dataset.val_source_episodes`，保持 `dataset.val_episodes=0`。两种默认配置都丢弃不完整的末批，`dataloader.batch_size` 应不超过训练窗口数。
- **实验对照**　DP3 末端策略使用 `pick_apple_actions.zarr` 和 `action_key=action_ee`。FlowMatch 使用 `action`，默认还对关节状态加噪声，可用 `dataset.augmentation_cfg=null` 关闭。
- **评估**　留出来源只决定哪些示教不参与训练。训练入口不会自动计算验证指标，可单独做开环对照或[真机评估](policy_deployment.md)。

## 读取开环对照窗口

[窗口读取器](../dexmani_real/dataprocess/action_windows.py)按检查点选取字段和窗口长度。段首历史不足时重复首帧，段尾只返回真实标签。默认 DP3 下，连续 12 行可生成 5 个窗口，拆成两段各 6 行则没有可用窗口。`window.source_row` 是末帧观测和首个动作标签在 Raw 中的行号，可用来定位误差较大的动作。

下面对留出示教计算关节策略的首步平均绝对误差，跳过沿用旧目标的行。请替换为可信检查点和实际留出的来源 ID。不同模型的窗口长度可能不同，逐帧对照时按来源 ID 和 `source_row` 取交集。

```python
import numpy as np
from dexmani_policy.deployment import load_policy
from dexmani_real.dataprocess.action_windows import iter_action_windows

policy = load_policy("/path/to/checkpoints/latest.pt", device="cpu", seed=0)
errors = []
try:
    windows = iter_action_windows(
        "datasets/pick_apple.zarr", policy.info, source_id="episode_20261209_100000"
    )
    for window in windows:
        if window.submitted[0]:
            action = policy.predict(window.observation)[0]
            errors.append(np.abs(action - window.targets[0]))
finally:
    policy.close()

print("参与统计的窗口数", len(errors))
if errors:
    print("逐关节 MAE (rad)", np.mean(errors, axis=0))
```

## 字段与单位

下表为 Zarr 的 `data/` 单行形状。关节角用弧度，位置用米。臂手向量先排 xArm7 的 7 个关节，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 `custom_eef_link`，[位姿编码](../dexmani_real/geometry/pose.py)依次拼接基座系 XYZ、旋转矩阵第一列和第二列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 最近一次完整提交的绝对关节目标 |
| `eef_pose` | 9 | 实测臂关节角经正运动学得到的末端位姿 |
| `action_ee` | 21 | 臂目标经正运动学得到的末端位姿，加上 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测臂手关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有任务物体合计 1024 点，按模板点序排列的基座系 XYZ |

**注意外参方向。** Raw 的 `camera_T_xarm_base_from_color` 将彩色相机坐标变到基座系。Zarr 的 [camera_extrinsic](../dexmani_real/geometry/camera.py) 取其逆变换的前三行。
