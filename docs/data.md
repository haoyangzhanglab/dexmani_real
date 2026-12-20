# 从 Raw 示教到训练与开环评估

**按整轮示教划分数据，按连续段采样窗口。** 同一轮的相邻片段往往包含几乎相同的场景。把它们分到训练集和验证集两侧会造成数据泄漏。

| 层次 | 负责模块 | 数据含义 |
| --- | --- | --- |
| Raw 录制 | Real [录制器](../dexmani_real/runtime/record.py) | 每行对应一个控制周期，配对动作前的观测与当拍提交结果 |
| Zarr 连续段 | Real [导出器](../dexmani_real/dataprocess/export_zarr.py) | 根据所需字段和监督来源筛行，遇到暂停或被剔除的行就分段 |
| 训练窗口 | [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) | 在段内取观测历史和动作序列，只用能产生训练窗口的训练段计算归一化统计量 |

## Raw 录制

每轮最多生成一份 Raw。`data.h5` 保存实测、目标、动作事件和各传感器的来源时间，`episode.json` 记录录制 UUID、结束原因和故障。启用 RGB-D 时，深度保存在 HDF5，`rgb.mp4` 与录制行一一对应。保存或复制时保留整个目录，旧格式单独归档。

| 来源 | 目录 | 内容 |
| --- | --- | --- |
| `teleop` | `episodes/<任务名>/episode_*` | [VR 示教](hand_retargeting.md) |
| `dagger_intervention` | `session_*/episode_*` | [DAgger](dagger.md) 的人工跟随片段 |
| `policy_rollout` | `session_*/episode_*` | [评估](policy_deployment.md#连接真机)时加 `--record-raw` 保存的自主轨迹 |

## 检查与真机回放

将示例路径换成实际录制。先用 `--info` 看结束原因、段长和提交情况。对完整臂手与 RGB-D 录制，再用 Rerun 对照图像、目标和实测。禁用 XHand 的录制可用于机械臂诊断，不能用于臂手联合监督或真机回放。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

### 真机回放

[回放](../dexmani_real/teleop/replay.py)按标称频率执行一个连续段的关节目标，包含合格的重发。用 `--segment` 选择从 0 开始的段号，或用 `--rows START STOP` 选择段内的 Raw 行区间 `[START, STOP)`。中断、截断、提交故障或无法核实的轮次不能回放。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --check
```

默认只做离线检查。若段内有等待、过流或无法确认取走的动作，按提示用 `--rows` 选择连续可用区间。核对实测值、目标限位、工作空间和碰撞提示。离散姿态检查无法保证连续路径安全。

**加 `--execute` 后通过预检即驱动真机，无需按 B。** 沿用离线检查过的区间，完成[现场检查](../README.md#标定与真机准备)，确认各关节实测起点与首行目标相差不超过 10°，各步满足限位与速度约束。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --execute
```

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受单份 Raw 或直接包含 `episode_*` 的目录，输出到新路径。合并时任务名和控制周期须一致。导出图像时分辨率须一致，深度还需统一尺度。场景点云需要录制时的外参，去桌面还需要[桌面标定](../README.md#标定与真机准备)。

### 固定留出集

下面用同一批示教比较 DP3 和 FlowMatch。先从至少两份有效示教中留出一份，其余用于训练。将 `val` 换成实际目录名，多份留出可重复使用 `--include`。后续[追加纠正](dagger.md#汇总多轮纠正)时沿用同一留出集，`--holdout` 按录制 UUID 排除所有相关片段。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --include "$val" --output datasets/pick_apple_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --holdout datasets/pick_apple_holdout.zarr --output datasets/pick_apple_train.zarr
```

只有一份示教时，可省略留出步骤，直接去掉第二条命令的 `--holdout` 及其路径做试训。这份数据不能同时作为独立评估集。

### 选择字段

所有预设都含 `joint_state` 和 `action`。训练时模型只读取所需输入。比较模型时，导出各自所需字段的并集，可以让各模型从相同的连续段采样。

| `--preset` | 附加字段 |
| --- | --- |
| `dp` | RGB |
| `dp3`（默认）、`maniflow` | 场景点云 |
| `flowmatch`、`sat`、`dqrise` | 场景点云、RGB 和相机内外参，也可供 DP、DP3、ManiFlow 使用 |
| `cordvip` | 手部和物体点云，需先做[物体标注](object_reconstruction.md#标注与导出) |
| `all` | [全部字段](#字段与单位)，包括触觉和物体标注 |

比较动作表示时，可为 DP3 导出 `--fields joint_state point_cloud action action_ee`，训练时分别指定 `action_key=action` 和 `action_key=action_ee`。FlowMatch 和 CordViP 的真机配方使用关节动作 `action`。

同时使用物体点云和 RGB 的策略需单独导出，例如 `--fields joint_state object_pointcloud rgb action`。此时图像跟随物体跟踪的来源帧。若选入 `point_cloud`（包括 `--preset all`），图像跟随场景点云，两种配图方式不能混用。

### 选择动作监督

默认 `--supervision human` 使用普通示教与人工纠正。自主轨迹用 `--supervision policy` 单独导出。**动作标签是提交的目标，关节是否到位要看后续实测。**

| Raw 动作事件 | 含义 | 动作监督 | 回放 |
| --- | --- | --- | --- |
| `new` | 新提交的目标，数值可与上一拍相同 | 可用 | 可用 |
| `resend` | 重发旧目标 | 排除 | 可用 |
| `wait` | 只有观测，没有提交目标 | 排除 | 排除 |

臂目标需已发布，手部写入需按时确认。过流、臂进程未取走目标或取走情况未知的行均不可用。例如 `new, new, wait, new, new` 在其余条件满足时导出两个长度为 2 的段。纯观测导出不按动作类型筛行。

- **录制中断**　默认拒收。人工复核后可用 `--reviewed-prefix SOURCE_ID STOP` 选取完整前缀 `[0, STOP)`，仍须通过时序和数据完整性检查。纯观测导出也需复核。
- **观测缺失或过期**　按所选模态剔除并切段，`--strict-missing` 改为拒收整轮。时效从原始来源计起，重复读取不会刷新时间。相机、触觉和物体跟踪分别使用 `camera.max_frame_age_s`、`hand.tactile_max_age_s` 和 `execution.hoi_max_age_s`。场景点云取 RGB-D 中较早的时间，触觉取所选通道五指中最早的时间。

检查 Zarr 的 `source_metadata` 和 `rejected_episodes` 确认入选来源与拒收原因。`source_episodes` 和 `source_row_ranges` 可将每段映射回 Raw 目录和行区间。

## 共用数据集训练 DP3 和 FlowMatch

在 Policy 环境中从 Real 仓库根目录运行。这里只传入训练集，`dataset.val_episodes=0` 表示不再划分内部验证集。独立留出集用于后面的[开环对照](#读取开环对照窗口)。FlowMatch 使用 DINOv3，已有权重可跳过下载。

```bash
(cd ../dexmani_policy && bash scripts/download_pretrained.sh dinov3)
data=(task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_train.zarr"
      action_key=action dataset.val_episodes=0)
root="$PWD/../dexmani_policy/experiments/pick_apple"
python -m dexmani_policy.train --config-name=dp3 "${data[@]}" hydra.run.dir="$root/dp3"
python -m dexmani_policy.train --config-name=flowmatch "${data[@]}" \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov3-small" hydra.run.dir="$root/flowmatch"
```

- **时间对齐**　默认窗口长 16，观测取 `t-1` 和 `t`，预测从 `t` 开始的 15 步，每次最多执行 8 步。不屏蔽填充动作时，长度为 `L` 的段可采样 `max(0, L - 7)` 个窗口。若凑不满一个批次，先核对段长，再减小 `dataloader.batch_size`。
- **划分与续训**　若使用内部验证集，Policy 按录制 UUID 和 `dataset.seed` 划分，再分别排除零窗口段。续训需保持原始行区间、监督来源、留出集和所用特征处理方式一致。增加示教后另开实验。
- **两阶段训练**　预训练与主策略对齐同一来源的 Raw 行区间。改变主策略窗口时，同步更新预训练的 `dataset.policy_window`。[CordViP](object_reconstruction.md#训练-cordvip) 可预训练编码器。DQ-RISE 的 `pretrain/vqvae_xhand` 默认从训练来源再留 10 份选码本，小数据集需调低其 `dataset.val_episodes`，让拟合和选模各有有效示教。

## 读取开环对照窗口

[iter_action_windows](../dexmani_real/dataprocess/action_windows.py)沿用检查点的训练窗口。段首重复首帧补齐观测历史，段尾只返回真实标签。最后一帧观测和首个目标来自同一控制行。下面用留出集计算首步逐关节平均绝对误差，将 `source_id` 换成上面选定的目录名。

```python
import numpy as np
from dexmani_policy.deployment import load_policy
from dexmani_real.dataprocess.action_windows import iter_action_windows

policy = load_policy("../dexmani_policy/experiments/pick_apple/dp3", device="cpu", seed=0)
windows = iter_action_windows(
    "datasets/pick_apple_holdout.zarr", policy, source_id="episode_20261209_100000"
)
errors = [np.abs(policy.predict(w.observation)[0] - w.targets[0]) for w in windows]
print("逐关节 MAE (rad)", np.mean(errors, axis=0))
```

比较不同模型时，按录制 UUID 和 `window.source_row` 取交集。开环误差衡量对示教目标的拟合程度，任务成功率需通过[真机评估](policy_deployment.md#评测口径)单独统计。

## 字段与单位

下表为 Zarr `data/` 的单行形状。位置用米，关节角用弧度。关节顺序为 xArm7 的 7 轴和 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端位姿依次为 `custom_eef_link` 在基座系的 XYZ、旋转矩阵第一列和第二列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` / `action_ee` | 9 / 21 | 实测臂关节对应的末端位姿 / 臂目标对应的末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置设置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 针孔图像，分别为 uint8 和 uint16。深度乘 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换，方向与 Raw 外参相反 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有物体合计 1024 点，按模板点序排列的基座系 XYZ |

`dt` 是标称控制周期。要核对观测、提交与设备反馈的实际时序，请查看 Raw。
