# 从示教录制到策略训练

**按整轮录制划分训练集和留出集，按连续段采样窗口。** 同一轮的相邻片段可能包含几乎相同的场景。先按录制身份划分，再从各段取样，可以防止同一轮数据同时进入训练和评估。

| 数据层次 | 负责模块 | 组织方式 |
| --- | --- | --- |
| Raw | [录制器](../dexmani_real/runtime/record.py) · [存储](../dexmani_real/storage/) | 每轮最多一份录制，按控制行配对动作前的观测与当拍提交结果 |
| Zarr | [导出器](../dexmani_real/dataprocess/export_zarr.py) | 按所需字段和监督来源筛选，保留连续段、原录制身份与行区间 |
| 训练窗口 | [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) | 在段内读取观测历史和动作序列，用训练数据计算归一化统计量 |

## Raw 录制

普通示教保存在 `episodes/<任务名>/episode_*/`。策略评估加 `--record-raw` 保存自主轨迹，[DAgger](dagger.md) 只保存人工纠正，两者都写入相应的 `session_*/episode_*/`。

复制或归档时保留整个目录。

| 文件 | 用途 |
| --- | --- |
| `data.h5` | 观测、提交目标、动作事件、各来源的时间戳和连续段边界。启用 RGB-D 时还包含深度图 |
| `episode.json` | 录制 UUID、结束原因和故障信息 |
| `rgb.mp4` | 启用 RGB-D 时保存的彩色画面，与录制行一一对应 |
| `hoi.h5` | [物体标注](object_reconstruction.md#标注与导出)生成的模板、位姿和有效标记 |

**深度格式决定可用的视觉流程。** 当前 Raw 保存原生深度，深度和彩色像素不能按相同下标直接配对。场景点云从深度相机反投影到基座系，导出的深度图则对齐到彩色相机。两者使用录制时的相机标定。

若出现 `native depth required`，说明录制缺少当前流程所需的原生深度。旧版已对齐深度的录制仍可检查关节轨迹，或用 `--preset dp` 导出 RGB 和关节数据。深度图、场景点云和物体跟踪需要重新采集原生 RGB-D，并按需重新标注、导出和训练。

## 检查与真机回放

将 `episode` 换成实际目录。先看结束原因、连续段和提交情况。包含 XHand 和原生 RGB-D 的录制还可用 Rerun 对照图像、目标与实测。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

### 真机回放

[回放](../dexmani_real/teleop/replay.py)按录制时的标称控制频率执行一段已提交的关节目标。先离线检查目标限位、步长和末端工作空间提示。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --check
```

段号从 0 开始。若段内含不可回放的行，用 `--rows START STOP` 代替 `--segment 0`，选择同一段内连续可用的 Raw 行，包含起点、不含终点。中断或无法核实的录制、未启用 XHand 的录制不能真机回放。

**加 `--execute` 后通过检查即运动，无需按 B。预检和执行均不检测碰撞。** 完成[现场检查](../README.md#标定与真机准备)，确认路径畅通。各关节实测起点与首行目标相差不得超过 10°，且必须满足首步限速。执行时使用与预检相同的区间。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --execute
```

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。

## 导出训练数据

[导出脚本](../scripts/export_zarr.py)接受一份 Raw 或直接包含 `episode_*` 的目录，写入新的 Zarr 路径。合并时任务名和控制周期须一致，图像分辨率及深度尺度也要与所选字段匹配。

### 选择字段

所有预设都包含 `joint_state` 和 `action`。按模型所需观测选择预设，或用 `--fields` 明确列出字段。额外字段也会参与有效性筛选，可能缩短可用片段。

| `--preset` | 附加内容 |
| --- | --- |
| `dp` | RGB |
| `dp3`（默认）、`maniflow` | 场景点云 |
| `flowmatch`、`sat`、`dqrise` | 场景点云、RGB 和相机内外参 |
| `cordvip` | 手部和物体点云，需先做[物体标注](object_reconstruction.md#标注与导出) |
| `all` | [全部字段](#字段与单位)，包括触觉与物体标注 |

场景点云需要录制时的外参。默认还会去除桌面，需提供对应的[桌面标定](../README.md#标定与真机准备)。比较关节和末端动作时，可用 `--fields joint_state point_cloud action action_ee` 一次导出两套标签。

### 选择动作监督

默认 `--supervision human` 选取普通示教和人工纠正。自主轨迹用 `--supervision policy` 单独导出。**训练标签是当拍提交的目标，实际到位情况要查看后续反馈。**

| 动作事件 | 含义 | 动作监督 | 回放 |
| --- | --- | --- | --- |
| `new` | 新提交的目标，数值可以和上一拍相同 | 可用 | 可用 |
| `resend` | 重发旧目标 | 排除 | 可用 |
| `wait` | 只有观测，没有提交目标 | 排除 | 排除 |

臂手动作需能核实机械臂进程已取走目标，手部写入已确认，且没有过流。暂停或剔除行会切断连续段。例如 `new, new, wait, new, new` 在其余条件满足时导出两个长度为 2 的段。只导出观测时不按动作类型筛行。

- 所需观测缺失或过期时，默认剔除相应行并切段。`--strict-missing` 改为拒收整轮。
- 录制中断时默认拒收。人工复核后，可用 `--reviewed-prefix SOURCE_ID STOP` 指定可用前缀 `[0, STOP)`，仍需通过时序和完整性检查。
- 导出后检查 `source_metadata` 和 `rejected_episodes`，再用 `source_episodes`、`source_row_ranges` 将连续段定位到原始录制。

### 固定留出集

下面从至少两份有效示教中留出一份，用其余示教训练 DP3。将 `val` 改为实际目录名，多份留出可重复使用 `--include`。要同时比较 DP3 和 FlowMatch，将两条命令的预设都改为 `flowmatch`，让两个模型使用相同的连续段。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --include "$val" --output datasets/pick_apple_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --holdout datasets/pick_apple_holdout.zarr --output datasets/pick_apple_train.zarr
```

`--holdout` 按录制 UUID 排除留出集中的所有来源。后续[追加人工纠正](dagger.md#汇总多轮纠正)时沿用这份留出集。只有一份录制时可先不划分，用于检查训练流程，不能据此评估泛化表现。

## 训练策略

在安装了 Policy 的环境中，从 Real 仓库根目录运行。训练只读取训练集，`dataset.val_episodes=0` 表示不再从中划分内部验证集。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/dp3"
```

若使用 `flowmatch` 预设导出的数据，还可训练 FlowMatch。先按 [Policy 说明](https://github.com/haoyangzhanglab/dexmani_policy)准备 DINOv3 权重。

```bash
python -m dexmani_policy.train --config-name=flowmatch \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov3-small" \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/flowmatch"
```

## 开环对照

[窗口读取器](../dexmani_real/dataprocess/action_windows.py)按检查点的训练配置构造观测历史。最后一帧观测与首个动作标签来自同一控制行，窗口不会跨段。下例计算一份留出示教上 DP3 首步预测的逐关节平均绝对误差，`source_id` 填写留出时使用的目录名。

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

比较模型时按录制 UUID 和 `window.source_row` 取共同窗口。开环误差衡量对示教目标的拟合程度，任务成功率需通过[真机评估](policy_deployment.md#评测口径)单独统计。

## 字段与单位

下表给出 Zarr `data/` 的单行形状。位置用米，关节角用弧度。臂手顺序为 xArm7 的 7 轴和 XHand 的 12 个 [SDK 关节](../dexmani_real/geometry/robot_model.py)。末端位姿由基座系下 `custom_eef_link` 的 XYZ、旋转矩阵第一列和第二列组成。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 实测关节角 / 已提交的绝对关节目标 |
| `eef_pose` / `action_ee` | 9 / 21 | 实测臂关节对应的末端位姿 / 臂目标对应的末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 彩色相机网格上的 uint8 图像和 uint16 深度，深度乘 `depth_scale_m_per_unit` 得到米制 Z |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换，方向与 Raw 外参相反 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测关节与手部模板生成的基座系 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有任务物体合计 1024 个基座系点，按模板点序排列 |

`dt` 是标称控制周期。核对实际观测、提交与反馈时序时请查看 Raw。
