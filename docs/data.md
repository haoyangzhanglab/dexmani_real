# 从 Raw 录制到训练与开环评估

**按整份 Raw 划分训练集与验证集，按连续段采样窗口。** 一轮实验最多保存一份 Raw。暂停、跳拍或筛掉中间动作后，同一份 Raw 可以导出多个 Zarr 段。来自同一轮的片段应放在同一侧，避免相近场景泄漏到验证集。

## Raw 录制

[录制器](../dexmani_real/runtime/record.py)把**动作前的观测**与**同一控制周期的提交结果**配成一行。`data.h5` 保存关节实测、动作目标、触觉、深度和时间信息，`rgb.mp4` 与录制行一一对应。人工示教还包含 VR 输入。

| 来源 | 位置 | 记录范围 |
| --- | --- | --- |
| `teleop` | `episodes/<任务名>/episode_*` | 普通 VR 示教 |
| `dagger_intervention` | `session_*/episode_*` | DAgger 人工跟随片段 |
| `policy_rollout` | `session_*/episode_*` | 评估时加 `--record-raw` 保存的自主轨迹 |

`action_events.kind` 区分新目标 `new`、重发 `resend` 和等待 `wait`。等待行只有观测，目标为 NaN。新目标允许与上一拍数值相同。判断机器人是否到位，要查看后续实测关节角。

`timing/rows` 保存各路数据的来源时间、控制与提交时刻，单位为纳秒。`timing/segment_starts` 标记段首。需要判断是否重新对齐 VR 时，查看 `vr_anchors.json`，因为跳拍也会断段。

## 检查与真机回放

把示例路径换成实际录制目录。先用 `--info` 查看结束原因、段长和提交覆盖，再用 Rerun 对照图像、目标与实测。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

### 真机回放

**[回放程序](../dexmani_real/teleop/replay.py)通过检查后直接驱动真机，无需按 B。** 先完成[现场检查](../README.md#标定与真机准备)，确认起始姿态和运动范围。多段录制必须指定 `--segment`，段号从 0 开始。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

回放使用该段逐行提交的关节目标。含等待行、过流或明确未被机械臂取走的目标时，整段拒绝回放。当前各关节与首行目标的偏差不能超过 10°，首步和后续各步还须满足限位与速度约束。实际间隔可能长于录制周期。

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。

## 导出训练数据

[导出器](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录，输出到新路径。合并时任务名与控制周期须一致。导出图像时核对分辨率，导出深度时还要核对深度尺度。场景点云需要录制时的外参，默认去桌面还需要[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple.zarr
```

### 选择字段

所有预设都包含 `joint_state` 和 `action`。根据模型选择附加观测，或用 `--fields` 显式列出所有需要的字段。

| `--preset` | 附加观测 |
| --- | --- |
| `dp` | RGB |
| `dp3`（默认）、`maniflow` | 场景点云 |
| `flowmatch`、`sat`、`dqrise` | 场景点云、RGB 和相机内外参。此组合也能训练 DP、DP3 和 ManiFlow |
| `cordvip` | 手部和物体点云，需先做[物体标注](object_reconstruction.md#标注与导出) |
| `all` | [全部字段](#字段与单位)，包括触觉、物体点云和末端动作 |

例如，使用 `--fields joint_state point_cloud action action_ee`，可在同一批示教上比较关节与末端策略。训练时用 `action_key=action` 或 `action_key=action_ee` 选择标签。只导出观测时，不按动作类型筛行。

### 选择动作监督

1. **选来源。** `--supervision human` 默认使用普通示教和 DAgger 人工纠正。自主录制需显式选择 `--supervision policy`。用 `--include` 或 `--exclude` 按来源 ID 选取录制。
2. **核对整轮。** 默认拒收中断、截断、提交故障或无法核实的录制。部署和 DAgger 的 Raw 要连同 `session_result.json` 归档。人工复核后可用 `--allow-interrupted` 放宽整轮筛选。
3. **选行并断段。** 只保留合格的 `new`，排除过流和明确未被臂进程取走的目标。每个缺口都会断段。放宽整轮筛选也不会把等待或重发变成标签。

例如，臂目标发布前短暂丢帧，恢复后可另起一段，前面的有效片段仍可导出。若臂目标已发布而手部提交失败，系统会记录部分提交，默认拒收该轮。

### 核对训练集

查看 Zarr 根属性 `source_metadata` 和 `rejected_episodes`，确认入选来源、行数和拒收原因。`source_episodes` 与 `source_row_ranges` 将每段映射到 Raw 来源及行区间 `[start, stop)`，`meta/episode_ends` 给出累计行数。可用窗口太少时，先检查筛选后的段长和等待行比例。

## 共用数据集训练 DP3 和 FlowMatch

在 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 环境中，从 Real 仓库根目录运行。以下示例假设两仓库并列，使用上面的 `flowmatch` 数据集，从至少两份入选 Raw 中留出一份。FlowMatch 使用 DINOv3，已有权重时可跳过下载。

```bash
(cd ../dexmani_policy && bash scripts/download_pretrained.sh dinov3)
data=(task_name=pick_apple zarr_path="$PWD/datasets/pick_apple.zarr" action_key=action
      dataset.seed=42 dataset.val_episodes=1)
root="$PWD/../dexmani_policy/experiments/pick_apple"
python -m dexmani_policy.train --config-name=dp3 "${data[@]}" hydra.run.dir="$root/dp3"
python -m dexmani_policy.train --config-name=flowmatch "${data[@]}" \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov3-small" hydra.run.dir="$root/flowmatch"
```

对比模型时固定数据集和划分参数，核对各实验 `config.yaml` 中的 `training_windows.episodes` 与 `validation_episodes`。只有一份示教时，可用 `dataset.val_episodes=0` 试训，并将批大小调到可用窗口数以内。追加纠正数据时，建议[单独保存留出集](dagger.md#跨轮固定验证集)。

若改用 DQ-RISE，先用训练集拟合 [XHand 码本](https://github.com/haoyangzhanglab/dexmani_policy#两阶段训练)。码本训练和选模都应避开主策略的留出示教。

## 读取开环对照窗口

[iter_action_windows](../dexmani_real/dataprocess/action_windows.py)按检查点的训练配置建窗。段首重复首帧补齐历史，段尾只返回真实标签。修改部署执行步数不会改变训练窗口。带相机内参的 RGB 要匹配训练分辨率，物体点云要匹配训练模板。

下例计算一份留出示教上，关节策略预测的第一步与示教目标之间的平均绝对误差。

```python
import numpy as np
from dexmani_policy.deployment import load_policy
from dexmani_real.dataprocess.action_windows import iter_action_windows

policy = load_policy("../dexmani_policy/experiments/pick_apple/dp3", device="cpu", seed=0)
source_id = policy.config["validation_episodes"][0][0]
errors = []
for window in iter_action_windows("datasets/pick_apple.zarr", policy, source_id=source_id):
    errors.append(np.abs(policy.predict(window.observation)[0] - window.targets[0]))

print("窗口数", len(errors))
if errors:
    print("逐关节 MAE (rad)", np.mean(errors, axis=0))
```

若留出集单独导出，直接传入其 Zarr 路径和来源 ID。逐帧比较时，按来源 ID 和 `window.source_row` 取交集。抓取成功率需通过[真机评估](policy_deployment.md#评测口径)单独统计。

## 字段与单位

下表为 Zarr 的 `data/` 单行形状。位置以米计，关节角以弧度计。关节向量先排 xArm7 的 7 轴，再排 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端取 `custom_eef_link`，9 维位姿依次为基座系 XYZ、旋转矩阵第一列和第二列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` / `action_ee` | 9 / 21 | 实测臂关节对应的末端位姿 / 臂目标对应的末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有物体合计 1024 点，按模板点序排列的基座系 XYZ |

**外参方向随用途变化。** Raw 保存彩色相机到基座的变换，用于把点云放到机器人坐标系。策略的 `camera_extrinsic` 使用逆变换，用于将基座系中的点投影到图像。
