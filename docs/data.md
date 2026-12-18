# 从 Raw 录制到训练与开环评估

一轮实验最多生成一份 Raw，一份 Raw 可包含多个连续段。导出时，每个入选的连续区间对应一个 Zarr episode。**采样训练窗口时不能跨段，划分训练集和验证集时不能拆分同一份 Raw。**

## Raw 录制

[VR 示教](hand_retargeting.md)默认保存在 `episodes/<任务名>/episode_*`。[策略评估](policy_deployment.md)与 [DAgger](dagger.md) 的录制保存在 `session_*/episode_*`。

| 文件 | 内容 |
| --- | --- |
| `data.h5` | 臂手实测状态、提交目标、触觉、对齐到彩色图的深度和时间表。人工示教还含 VR 腕姿与关键点 |
| `rgb.mp4` | 按录制行排列的彩色图像 |
| `arm_goal_takes.json` | 有臂目标取走记录时保存，按发布时间查询取走结果 |
| `vr_anchors.json` | 有 VR 重新锚定记录时保存。每项以 `control_ns` 对应第一条完整提交的 Raw 行，`hand_mapping` 为绝对手形 `absolute` 或相对指尖位移 `relative` |
| `hoi.h5` | 可选的[物体位姿标注](object_reconstruction.md#标注与导出)，导出 `object_pointcloud` 时需要 |

控制循环先读取观测，再下发本拍目标。[录制器](../dexmani_real/runtime/record.py)把观测和提交结果配成一行。**完整提交**表示臂目标已发布给控制进程，手目标已在期限内获得对应的 SDK 写入确认，且本次提交通过了最终运行状态检查。实际运动看后续的 `arm_qpos` 和 `hand_qpos`。

| 采集来源 `collection_source` | 写入哪些行 | 用途 |
| --- | --- | --- |
| `teleop` | VR 示教中完整提交的动作及对应观测，段内短暂等包时只记观测 | 基础示教 |
| `dagger_intervention` | 只录人工接管期间的跟随，等包规则与示教相同 | 追加纠正 |
| `policy_rollout` | 自主评估启用 `--record-raw` 后，每段从首次完整提交开始。段内等待预测时可只写观测，目标为 NaN | 单独分析自主轨迹 |

同一行的各路观测可能来自不同时刻。[时间表](../dexmani_real/storage/schema.py) `timing/rows` 保留各自的来源时间、控制拍起点、观测读取完成时间、臂目标发布时间和手部回执时间，单位为主机单调时钟纳秒。`timing/segment_starts` 给出每段的首行。

VR 跟随中，短暂重读或仅一路更新时，保留腕部、关键点各自原有的接收时间。该拍记为 `wait`，两个动作时间为零，臂手目标均为 NaN。每段从首个完整提交开始。超出[等包窗口](hand_retargeting.md#暂停与恢复)、两路时差超限、跳拍或离合都会断段。

`action_events` 与时间表逐行对应。`kind` 为 `new`（新解或新策略动作）、`resend`（遥操作拒解后重发）或 `wait`（该行未提交）。连续两个新解可以相同。`sdk_codes` 按顺序记录一次提交中的手部写入返回码，未用位置填 −1。只有 CRC 错误允许重试。完整写入的末次返回码必须是成功或过流告警，记录中间不能有空位。`overcurrent` 和 `overcurrent_joint_mask` 来自本拍手部实测，写入时返回的过流码 1501035 另存于 `sdk_codes`。

以臂目标发布时间的十进制字符串查 `arm_goal_takes.json`。正值表示臂进程取走目标的时刻，0 表示被覆盖或确认停机时仍未取走，缺项表示未知。取走后还要生成伺服参考并下发，不能据此判定到位。保持等操作也可出现在表中。策略评估和接管的[提交记录](policy_deployment.md#追溯某一步)按 `control_ns` 与 Raw 行匹配。

离合暂停不产生动作行。重新跟随时从新段开始，按 `vr_anchors.json` 重建腕姿与手形映射。普通跳拍也能产生 `segment_starts`，但可以沿用原映射。旧数据缺少锚点记录时，无法仅从分段推断所有重新锚定时刻。

## 检查与真机回放

将 `episode` 换成实际录制目录。先离线查看来源、结束原因、分段和标注覆盖，再用 Rerun 对照目标与实测轨迹。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

例如，某段轨迹显示 `完整提交 18/24`，表示 24 行中有 18 行完整提交，剩下的 6 行是等待。**真机回放**要求逐行完整提交，因此不能回放这一段。示教和接管中的 VR 等包也适用这条规则。

`--info` 显示文件结束原因和最终轮次结果。部署和 DAgger 按同目录 `session_result.json` 的发布路径核实对应轮次。例如操作员结束后，收回模型任务时才发现故障，文件可以是 `operator`，最终结果是 `failed`。找不到唯一对应路径时标为未核实。遥操作直接使用文件结束原因。

遇到截断或提交故障，核对 `recording_truncated_reason` 和录制目录旁的 `episode_*.submission-failures.json`。导出前人工筛选示教，避免将自主动作或故障片段混入训练集。

### 真机回放

**[回放程序](../dexmani_real/teleop/replay.py)检查通过后立即驱动真机，无需按 B。** 先完成[现场检查](../README.md#标定与真机准备)，选择逐行完整提交的连续段。确认目标都在关节限位内，当前各关节实测角与首行目标相差不超过 10°。段号从 0 开始，多段录制必须选定一段。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

回放要求有 `action_events`。连接前检查选中段有无过流告警或明确未取走的臂目标，发现异常时拒绝回放整段，避免跨过问题行拼接轨迹。缺失臂取走回执时，无法核实对应目标是否被取走。

程序还会按录制的标称控制周期检查整段相邻目标变化量。首行还要通过从最新实测起算的[单步检查](policy_deployment.md#提交时限与动作连续性)。连续两行的发布时间至少相隔一个标称周期，迟到不追发，实际耗时和运动可能与示教不同。**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后可按 **H** 回位退出。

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

### 选择动作监督

含 `action` 或 `action_ee` 时，默认使用 `--supervision human`。仅导出观测时，保留全部符合所选字段要求的行。

| 选项 | 入选来源和行 |
| --- | --- |
| `--supervision human` | `teleop` 和 `dagger_intervention` 的合格新动作 |
| `--supervision policy` | 仅 `policy_rollout` 的合格新动作 |
| `--allow-interrupted` | 经人工复核后，可与上述任一方式组合，允许从未核实、取消、故障或截断的轮次中选择合格新动作 |
| `--supervision all` | **诊断用**。保留所有来源和所有行，包括未核实轮次、重发和告警。等待行的动作沿用段内最近一次提交 |

默认要求文件和轮次都以 `operator`、`quit` 或 `duration_complete` 结束，无截断或提交故障报告。**Q** 保存退出，运行中收到 `SIGTERM` 记为取消。这些条件不能判定任务成功。

部署与接管还要在同目录的 `session_result.json` 找到唯一对应的已发布路径，核对行数和连续段长度。轮次中的提交故障和独立的故障记录均生效。缺失或不匹配的轮次标为未核实。

新动作须标为 `new`，排除手部实测或 SDK 有过流告警的行，以及明确未被臂进程取走的目标。缺少取走回执时单独统计为未知。保留原始段边界，每剔除一行就断段，训练窗口不会跨过缺口。

采集前先试录一段，检查 `wait` 的占比和筛选后的连续长度。若腕部与手形的有效配对频率低于控制频率，Raw 里连续的一段可能只导出很多单帧训练段。普通示教可降低 `teleop.control_hz`，并让训练和部署使用相同周期。DAgger 沿用策略频率，需要保证 VR 供数能跟上。

含动作的导出要求有联合提交时间和 `action_events`，包括 `--supervision all`。缺失事件时仍可在时间表有效的前提下单独导出观测。`--preset all` 只选字段，动作筛选仍由 `--supervision` 控制。

### 核对训练集

| 关注点 | 查看 Zarr |
| --- | --- |
| 哪些来源入选 | 根属性 `source_metadata` 包含来源、文件及最终结束原因、原段长度、`selected_rows` 和动作统计 `action_counts`。`rejected_episodes` 为不合格的 Raw，`excluded_episodes` 为主动排除的 Raw |
| 每段对应哪些行 | `source_episodes` 和 `source_row_ranges` 对应来源 ID 和原始行区间 `[start, stop)`。`meta/episode_ends` 是各段累计行数 |
| 哪些动作可用 | `meta/action_events` 保留入选行的动作事件。`meta/action_submitted` 表示本行完整提交，重发也为真。过流、SDK 重试、臂未取走等统计可能重叠 |
| 臂目标何时被取走 | `meta/action_arm_taken_ns` 按行保留主机单调时钟纳秒。0 表示确定未取走，−1 表示没有记录或该行未提交，结合 `meta/action_submitted` 区分 |

导出会核对整份 Raw 的控制时钟、联合提交时间和所需来源的时序。导出动作时，事件、目标与提交记录也必须逐行一致。需要读取视频时，所有帧都要通过时间戳和尺寸检查。重复相机帧使用该来源第一次出现时的图像，即使首行被剔除。

只为入选行构建特征。被剔除行的触觉缺失标记、物体跟踪缺口或未使用的空深度不会单独导致整份 Raw 被拒。所选触觉必须在入选行五指齐全，非空时间戳不能跨缺口倒退。`--supervision all` 和纯观测导出会检查全部行的所选模态。

所需数据损坏或没有入选行时拒收该来源。`--include` 和 `--exclude` 互斥，各可重复指定来源 ID。`--include` 明确指定的来源缺失或不合格时，导出中止。只对实际选入的目录检查重复别名。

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
