# 从 Raw 录制到训练与开环评估

**按整轮示教划分训练集和验证集，按连续段采样窗口。** 一轮实验最多保存一份 Raw。暂停、跳拍或导出筛行都可能让一份 Raw 产生多个连续段。同一轮的片段应留在同一侧，避免相邻场景泄漏到验证集。

## Raw 录制

[录制器](../dexmani_real/runtime/record.py)把**动作前的观测**与**同一控制周期的提交结果**配成一行。`data.h5` 保存关节实测、动作目标、触觉、深度和时间信息，`rgb.mp4` 与录制行一一对应。人工示教还包含 VR 输入。

| 来源 | 位置 | 记录范围 |
| --- | --- | --- |
| `teleop` | `episodes/<任务名>/episode_*` | 普通 VR 示教 |
| `dagger_intervention` | `session_*/episode_*` | DAgger 人工跟随片段 |
| `policy_rollout` | `session_*/episode_*` | 评估时加 `--record-raw` 保存的自主轨迹 |

`action_events.kind` 区分新提交 `new`、重发 `resend` 和等待 `wait`。新提交的目标可与上一拍数值相同。等待行只有观测，目标为 NaN。

臂手、触觉、相机和 VR 保留各自的来源时间。RGB 与深度按主机首次接收时间计龄，重复帧沿用原时间。自主录制使用场景或物体点云时保存该云的来源图像，普通示教和人工接管保存当拍相机帧。查看连续段用 `timing/segment_starts`，查看 VR 重新对齐位置用 `vr_anchors.json`。

## 检查与真机回放

把示例路径换成实际录制目录。先用 `--info` 查看结束原因、段长和提交覆盖，再用 Rerun 对照图像、目标与实测。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

### 真机回放

[回放](../dexmani_real/teleop/replay.py)逐行执行一个连续段的已提交关节目标，包含正常重发。多段录制必须用 `--segment` 指定段号，从 0 开始。先做离线检查。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --check
```

中断、截断、提交故障或无法核实的轮次不能回放。所选段含等待行、过流或明确未被机械臂取走的目标时也会拒绝。`--check` 还会报告离散姿态下的碰撞和工作区风险，无法保证连续路径安全。

**去掉 `--check` 后，通过检查就直接驱动真机，无需按 B。** 先完成[现场检查](../README.md#标定与真机准备)。各关节实测起点与首行目标的偏差不能超过 10°，各步还须满足限位和速度约束。

```bash
python scripts/replay_episode.py "$episode" --segment 0
```

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录，输出到新路径。合并时任务名与控制周期须一致。导出图像时分辨率须一致，导出深度还需统一深度尺度。场景点云需要录制时的外参，默认去桌面还需要[桌面标定](../README.md#标定与真机准备)。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --output datasets/pick_apple.zarr
```

### 选择字段

预设都包含 `joint_state` 和 `action`。要在相同样本上比较模型，可以一次导出各模型需要的字段，训练时分别选择输入。

| `--preset` | 附加观测 |
| --- | --- |
| `dp` | RGB |
| `dp3`（默认）、`maniflow` | 场景点云 |
| `flowmatch`、`sat`、`dqrise` | 场景点云、RGB 和相机内外参。此组合也能训练 DP、DP3 和 ManiFlow |
| `cordvip` | 手部和物体点云，需先做[物体标注](object_reconstruction.md#标注与导出) |
| `all` | [全部字段](#字段与单位)，RGB 和深度与场景点云同源。物体点云可以沿用更早的观测 |

用 `--fields` 可显式列出所需字段。例如 `--fields joint_state point_cloud action action_ee` 可用于比较关节与末端动作表示。只导出观测时不按动作类型筛行。

**物体点云搭配 RGB 时单独导出**，如 `--fields joint_state object_pointcloud rgb action`。此时图像随物体跟踪锚点取帧。若同时选择 `point_cloud`（包括 `--preset all`），图像跟随场景云。两者在物体跟踪短时丢失时可能相差数拍。配图来源记录在 `data_processing.rgb.source` 中。

### 选择动作监督

[导出器](../dexmani_real/dataprocess/export_zarr.py)按来源筛选录制、按动作和观测筛选控制行，再由[特征转换模块](../dexmani_real/dataprocess/conversion.py)生成训练数组。比如连续五拍为 `new, new, wait, new, new`，其余条件都满足时，导出得到两个长度为 2 的段，窗口不会跨过中间的等待拍。

| 筛选层次 | 默认行为 | 使用说明 |
| --- | --- | --- |
| 来源 | `--supervision human` 使用普通示教与人工纠正 | 自主轨迹用 `--supervision policy` |
| 整轮 | 拒收中断、截断、提交故障或无法核实的录制 | 人工复核后可用 `--allow-interrupted` 放宽整轮筛选 |
| 动作 | 仅保留合格的 `new`，排除过流和明确未被臂进程取走的目标 | 取走状态未知时只能确认发布 |
| 观测 | 需要的信号缺失、跟踪不完整或来源过期时拒收该份 Raw | 复核后可用 `--split-missing` 剔除缺失行并切段 |

部署和接管录制请连同 `session_result.json` 和故障记录一起归档。放宽筛选仍会检查时间表、提交回执和数据转换结果。

### 观测时效

导出使用本次 `--config` 中的时限。数据年龄从来源时刻算到该行观测时刻，达到时限即过期。

| 输入 | 计龄依据 | 时限 |
| --- | --- | --- |
| 独立导出的 RGB 或深度 | 分别取 `rgb_ns`、`depth_ns` | `camera.max_frame_age_s` |
| 场景点云及同源配图 | RGB-D 两路中较早的 `camera_ns` | `camera.max_frame_age_s` |
| 物体点云及锚点深度 | 原锚点的 `camera_ns`。若还用 RGB，锚点 RGB 也须满足相机时限 | `execution.hoi_max_age_s` |
| 触觉 | 每个所选通道取五指最早的采样时刻 | `hand.tactile_max_age_s` |

### 核对训练集

先检查 Zarr 根属性 `source_metadata` 和 `rejected_episodes`，确认入选来源、缺失行和拒收原因。`source_episodes` 与 `source_row_ranges` 将每段映射回 Raw 来源和行区间 `[start, stop)`，`meta/episode_ends` 给出各段累计行数。窗口太少时，先看筛选后的段长。

`data_processing` 记录所选字段的处理参数，包括导出时限 `max_age_s`。物体标注时的保持上限另记在 `object_pointcloud.hold_max_age_s`。放宽导出时限无法恢复录制或标注时已经丢失的数据。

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

比较时核对两次训练的 `training_windows.episodes` 与 `validation_episodes`。只有一份示教时，可设 `dataset.val_episodes=0` 试训。小样本试训时，将 `dataloader.batch_size` 调到可用训练窗口数以内。追加纠正数据时，建议[单独保存留出集](dagger.md#跨轮固定验证集)。训练 DQ-RISE 时，[XHand 码本](https://github.com/haoyangzhanglab/dexmani_policy#两阶段训练)也应只用训练示教拟合。

## 读取开环对照窗口

[iter_action_windows](../dexmani_real/dataprocess/action_windows.py)沿用检查点的训练窗口，段首重复首帧补齐历史，段尾只返回真实标签。最后一帧观测与首个动作标签来自同一控制行。下例使用上面留出的一份示教，计算第一步逐关节平均绝对误差。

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

单独导出留出集时，传入对应的 Zarr 路径和来源 ID。比较不同模型时按来源 ID 和 `window.source_row` 取交集。开环误差衡量模型对示教目标的拟合程度，任务成功率需通过[真机评估](policy_deployment.md#评测口径)单独统计。追溯异步执行的动作时，按[实际推理请求](policy_deployment.md#追溯某一步)对齐。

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

训练时以 `action_key=action` 或 `action_key=action_ee` 选择动作表示。`dt` 为标称周期，实际时序见 Raw。

**外参方向随用途变化。** Raw 保存彩色相机到基座的变换，用于把点云放到机器人坐标系。策略的 `camera_extrinsic` 使用逆变换，用于将基座系中的点投影到图像。
