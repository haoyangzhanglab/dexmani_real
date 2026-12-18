# 从 Raw 录制到训练与开环评估

**按整份 Raw 划分训练集和验证集，按连续段采样窗口。** 一轮实验最多生成一份 Raw。暂停、跳拍或筛选掉中间的动作，都可能把一轮拆成多个 Zarr episode。把同一轮的片段分到训练集和验证集，会让相近场景同时出现在两边。

## Raw 录制

[录制器](../dexmani_real/runtime/record.py)将观测和同一控制周期的提交结果配成一行。`data.h5` 保存臂手实测、关节目标、触觉、深度和时间表，人工示教还包含 VR 输入。`rgb.mp4` 与录制行一一对应。

| 来源 | 目录 | 记录范围 |
| --- | --- | --- |
| `teleop` | `episodes/<任务名>/episode_*` | 普通 VR 示教 |
| `dagger_intervention` | `session_*/episode_*` | DAgger 的人工跟随片段 |
| `policy_rollout` | `session_*/episode_*` | 评估时加 `--record-raw` 保存的自主轨迹 |

**完整提交**表示机械臂目标已发布，手部写入已在期限内确认，最终运行状态检查通过。判断机器人是否到位，要对照后续的 `arm_qpos` 和 `hand_qpos`。

- `action_events.kind` 区分新目标 `new`、重发 `resend` 和等待 `wait`。等待行只记录观测，Raw 动作目标为 NaN。连续两个新目标可以相同。
- `timing/rows` 保留每路数据的来源时间、控制时刻和动作提交时间，使用主机单调时钟，单位为纳秒。`timing/segment_starts` 给出各段首行。
- `vr_anchors.json` 记录建立映射的控制时刻和手形模式。跳拍也会断段，判断是否重新对齐应看锚点记录。`arm_goal_takes.json` 可核对臂进程是否取走目标。
- 使用物体点云时，[离线标注](object_reconstruction.md#标注与导出)另存为 `hoi.h5`。

## 检查与真机回放

将 `episode` 换成实际目录。先用 `--info` 查看来源、结束原因、分段和提交覆盖，再用 Rerun 对照动作与反馈。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

先比较每段的完整提交数和总行数。有等待行的段不能直接回放，导出训练数据时还要检查筛选后的段长。

### 真机回放

**[回放程序](../dexmani_real/teleop/replay.py)通过检查后立即驱动真机，无需按 B。** 先完成[现场检查](../README.md#标定与真机准备)。段号从 0 开始，多段录制必须指定 `--segment`。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

选中段必须逐行完整提交，通过关节限位和相邻目标步长检查，且无过流告警或明确未取走的臂目标。当前各关节与首行目标相差不得超过 10°，首步还需满足[单步限速](policy_deployment.md#提交时限与动作连续性)。回放按标称周期发送关节目标，实际运动可能与示教不同。

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。

## 导出训练数据

[导出器](../scripts/export_zarr.py)接受一份 Raw 或直接包含 `episode_*` 的目录。合并的数据应具有相同任务名和控制周期，输出路径需尚不存在。场景点云需要录制时的相机外参，默认去桌面还需要[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple.zarr
```

| 导出方式 | 用途 |
| --- | --- |
| `--preset dp3`（默认） | 实测关节 `joint_state`、场景点云 `point_cloud` 和关节动作 `action` |
| `--preset flowmatch` | 在 DP3 字段上增加 `rgb`、`camera_intrinsic` 和 `camera_extrinsic`，两种策略可共用 |
| `--preset all` | 导出全部字段，需要触觉和物体标注 |
| `--fields` | 自选字段。例如 `--fields joint_state point_cloud action action_ee` 可在同一批示教上比较关节与末端策略 |

### 选择动作监督

`--preset` 或 `--fields` 决定导出哪些字段，`--supervision` 决定哪些行提供动作标签。只导出观测时保留所有符合所选字段要求的行。

| 监督方式 | 入选数据 |
| --- | --- |
| `human`（默认） | 普通示教和 DAgger 纠正中的合格新动作 |
| `policy` | 自主评估中的合格新动作 |
| `all` | 用于诊断，保留所有来源及等待、重发和告警行。等待行沿用段内上次提交的目标 |

默认筛选先核对整轮是否正常结束、有无截断或提交故障。部署和 DAgger 需保留同目录的 `session_result.json` 供核实。正常结束只说明录制流程完成，任务是否成功仍需人工判断。

`human` 和 `policy` 只保留 `new`，剔除过流和确定未被臂进程取走的目标。缺少取走记录时单列为未知。人工复核后，可加 `--allow-interrupted` 允许从中断或未核实的轮次选取合格新动作。

**每个缺口都会断段。** 例如，一份 32 行的 Raw 原有两段，第一段中间连续出现一次等待和一次重发。其余动作都合格时，默认导出 30 行、3 段，`--supervision all` 保留原来的 32 行、2 段。

### 核对训练集

先检查 Zarr 根属性 `source_metadata` 和 `rejected_episodes`，确认入选来源、行数和拒收原因。`source_episodes` 与 `source_row_ranges` 将每段映射回 Raw 来源及原始行区间 `[start, stop)`，`meta/episode_ends` 给出各段累计行数。

若可用窗口过少，重点看 `wait` 的比例和筛选后的段长。普通示教可按 VR 供数能力调整 `teleop.control_hz`，DAgger 沿用策略频率。需要严格限定数据集时，用 `--include` 指定来源 ID，或用 `--exclude` 排除已知问题录制。

## 共用数据集训练 DP3 和 FlowMatch

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 训练环境中，从本仓库根目录运行。两仓库并列时，先在 DexMani Policy 根目录执行 `bash scripts/utils/download_pretrained.sh dinov2` 准备 FlowMatch 的图像权重。

下面的 Bash 示例让两种策略使用同一份示教、关节标签和留出集。将 `val` 改为已入选的来源 ID，至少另留一份示教用于训练。

```bash
val=episode_20261209_100000
data=(task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr" action_key=action
      dataset.val_episodes=0 "dataset.val_source_episodes=[$val]")
python -m dexmani_policy.train --config-name=dp3 "${data[@]}"
python -m dexmani_policy.train --config-name=flowmatch "${data[@]}" \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov2-small"
```

只有一份示教时，可去掉 `dataset.val_source_episodes` 做小规模试训，并将 `dataloader.batch_size` 调到不超过可用窗口数。比较 DP3 末端策略时，选择同时导出 `action_ee` 的数据集并改用 `action_key=action_ee`。

## 读取开环对照窗口

[iter_action_windows](../dexmani_real/dataprocess/action_windows.py)按检查点读取观测历史和动作标签，段首补齐历史，段尾只返回实际存在的标签。下例计算留出示教上的关节策略首步平均绝对误差。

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
            prediction = policy.predict(window.observation)[0]
            errors.append(np.abs(prediction - window.targets[0]))
finally:
    policy.close()

print("窗口数", len(errors))
if errors:
    print("逐关节 MAE (rad)", np.mean(errors, axis=0))
```

不同模型可能使用不同窗口长度。逐帧比较时，按来源 ID 和 `window.source_row` 取交集。抓取成功率需通过[真机评估](policy_deployment.md#评测口径)单独统计。

## 字段与单位

以下是 Zarr 的 `data/` 单行形状。位置单位为米，关节角为弧度。关节向量先排 xArm7 的 7 轴，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 `custom_eef_link`，9 维位姿按基座系 XYZ、旋转矩阵第一列和第二列拼接。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` / `action_ee` | 9 / 21 | 由实测臂关节计算的末端位姿 / 由臂目标计算的末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 由实测关节和手部模板得到的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有任务物体合计 1024 点，按模板点序排列的基座系 XYZ |

**外参方向容易混淆。** Raw 的 `camera_T_xarm_base_from_color` 将彩色相机坐标变换到基座系，Zarr 的 [camera_extrinsic](../dexmani_real/geometry/camera.py) 取其逆变换的前三行。涉及正运动学的字段在 `data_processing` 中记录 URDF 摘要，可用于核对训练和部署的模型。
