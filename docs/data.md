# 从示教录制到策略训练

**按整轮录制划分训练集和留出集，按连续片段采样训练窗口。** 同一轮中的画面和动作往往十分相似，即使中途暂停，也应把这轮的所有片段放在同一个集合里。

## Raw 录制

[VR 示教](hand_retargeting.md)每轮保存在 `episodes/<任务名>/episode_*/`。策略评估加 `--record-raw` 或使用 [DAgger](dagger.md) 时，录制保存在对应会话的 `session_*/episode_*/` 下。

归档时保留整个目录。`data.h5` 保存传感器数据、动作目标和设备反馈，`episode.json` 记录结束原因与故障。录制了 RGB-D 时还有 `rgb.mp4`，深度保存在 `data.h5` 中。`hoi.h5` 是可选的[物体位姿标注](object_reconstruction.md#标注与导出)。

## 检查录制

将 `episode` 换成实际录制目录。先检查本轮是否正常结束、哪些动作被排除、还剩哪些连续段。仅录低维信号时也可用 `--info`。

```bash
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
```

含 XHand 和 RGB-D 的录制可用 Rerun 查看。默认视图显示原始画面和各控制时刻可见的最新反馈，`--aligned` 显示[按观测时间对齐](#单拍观测对齐)的关节与画面。

```bash
python scripts/visualize_episode.py "$episode" --max-frames 60
python scripts/visualize_episode.py "$episode" --aligned --max-frames 60
```

建议选一次抓取，对照手指开始闭合、接触物体和实测关节变化的时刻。若画面与手形错位，先看 `--info` 中的相机丢帧、RGB 与深度时间差及动作提交延迟。

`--aligned` 优先显示策略实际使用的画面。示教有物体跟踪标注时，默认显示跟踪所用的画面，加 `--no-hoi` 可查看场景点云的对齐结果。

确认录制可用后，可直接[导出训练数据](#导出训练数据)。如需在机器人上复现动作，另见[真机回放](#真机回放)。

## 导出训练数据

`export_zarr.py` 接受一份 Raw 或直接包含多份 `episode_*` 的目录。合并的数据应具有相同的任务名、控制频率和所选字段的采集条件。每次导出使用新的输出路径。

批量导出时，如果某轮的控制记录、所选原生流或必需采集参数无效，导出器会将该轮及原因记入 `rejected_episodes`，继续处理其他录制。若该轮由 `--include` 或 `--reviewed-prefix` 明确指定，或全部录制都被拒收，导出会失败且不发布目标目录。计算或写盘异常也会中止导出。

### 选择字段

按模型需要选择 `--preset`。所有预设都含关节实测 `joint_state` 和关节目标 `action`。

| 预设 | 额外观测 |
| --- | --- |
| `dp` | RGB |
| `dp3`（默认）、`maniflow` | 场景点云，默认需要相机外参和桌面标定 |
| `flowmatch`、`sat`、`dqrise` | 场景点云、RGB 和相机内外参 |
| `cordvip` | 手部和物体点云，需要[物体跟踪结果](object_reconstruction.md#标注与导出) |

自选字段时用 `--fields` 替代 `--preset`。例如，`--fields joint_state point_cloud action action_ee` 同时导出关节和末端动作。额外观测会参与对齐和筛选，可能改变可用片段。场景点云和物体点云需分开导出。

### 固定留出集

以 DP3 为例，至少需要两轮有效示教。将 `val` 改为留出录制的目录名。先导出留出集，再用 `--holdout` 从训练集中排除这些录制的所有片段。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --include "$val" --output datasets/pick_apple_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --holdout datasets/pick_apple_holdout.zarr --output datasets/pick_apple_train.zarr
```

多轮留出可重复指定 `--include`。后续[追加人工纠正](dagger.md#汇总多轮纠正)时沿用同一份留出集。只有一轮示教时，可以先导出用于检查训练流程，无法据此评估泛化表现。

### 选择动作监督

默认 `--supervision human` 使用普通示教和 DAgger 人工纠正。需要自主策略生成的标签时，用 `--supervision policy` 单独导出普通策略录制。

**动作标签是当拍提交并获得设备确认的绝对目标。** 机械臂须收到首次伺服成功回执，手部须在期限内确认写入。实际是否到位要查看后续关节反馈。

| 动作 | 用于训练 | 可回放 |
| --- | --- | --- |
| 已确认的新目标，即使数值与上一拍相同 | 是 | 是 |
| 已确认的旧目标重发 | 否 | 是 |
| 保持、未确认、失败或受过流影响的动作 | 否 | 否 |

跳拍、采样间隔超过 1.5 个控制周期、暂停、切换控制权或剔除中间行都会分段。导出后检查保留行数、段长和剔除原因。需要定位原始片段时，查看 Zarr 的 `source_episodes` 和 `source_row_ranges`。

- 缺失或过期的必需观测会使对应行被剔除。加 `--strict-missing` 可拒收整轮。
- 中断录制默认不导出。人工复核后，可用 `--reviewed-prefix SOURCE_ID STOP` 仅保留从第 0 行到 `STOP` 之前的部分，不能越过首次提交故障。

## 训练策略

在安装了 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的环境中，从 Real 仓库根目录运行。已单独导出留出集，因此设置 `dataset.val_episodes=0`，避免再拆分训练集。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/dp3"
```

训练 FlowMatch 时，将上面两条导出命令的预设都改为 `flowmatch`，使用新的输出路径，并按 Policy 说明准备 DINOv3 权重。以下示例假定训练集命名为 `pick_apple_flowmatch_train.zarr`。

```bash
python -m dexmani_policy.train --config-name=flowmatch \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_flowmatch_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  initialization.rgb="$PWD/../dexmani_policy/data/pretrained/dinov3-small" \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/flowmatch"
```

## 开环对照

在留出示教上，用相同的观测历史比较模型首步预测和示教目标。下面计算 DP3 每个关节的平均绝对误差。`source_id` 填写留出录制的目录名。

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

开环读取和部署按检查点声明的观测字段核对处理参数。Zarr 可以包含额外字段。即使检查点和 Zarr 中的 `alignment` 完全相同，所用字段仍须声明有效的来源、采样频率和对齐规则。缺少这些信息时应复核导出和训练所用的数据。

比较模型时，按录制身份和 `window.source_row` 选取共同窗口。开环误差衡量对示教目标的拟合程度，任务成功率需通过[真机评估](policy_deployment.md#评测口径)统计。

## 单拍观测对齐

一次控制采样称为一拍。在线部署和离线导出只用当拍已收到的样本，额外录制的通道不参与模型输入对齐。时间取自主机发起臂手查询或收到相机、VR 数据的时刻，无法据此确定硬件曝光或关节到位时刻。

- **关节**　取所需动态信号各自最新可用时间中的最早值作为参考。用参考时刻两侧的实测值线性插值，跨度最多为该设备两个采样周期，禁止外推。
- **图像**　选距参考时刻最近的合格帧，等距时取较新帧。单独使用 RGB 或深度时按各自时间选帧，联合使用时按两者中较早的时间选帧。两路时间差及各自与参考时刻的偏差均不得超过一个相机周期。偶发丢帧时仍可用合格的真实帧。
- **深度流校验**　读取原生深度时，先核对深度帧数与相机记录条数、分辨率和 `uint16` 类型。即使缺少的是未选中的末帧，也会拒绝这份 Raw。单独导出深度无需解码 RGB 视频。
- **物体点云**　沿用跟踪结果对应的原始画面与时间。
- **触觉**　每根手指取参考时刻及以前最近的有效读数，逐指检查时效。

控制求解可使用更新的实测反馈。训练时，最后一帧观测与第一个动作标签取自同一控制行。每段开头缺少历史时，Policy 重复该段首帧。

## 字段与单位

下表为 Zarr `data/` 的单行形状。位置用米，角度用弧度，关节顺序为 xArm7 的 7 轴在前、XHand 的 12 个关节在后。末端位姿取基座系下 `custom_eef_link` 的 XYZ 和旋转矩阵前两列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_state` / `action` | 各 19 | 对齐后的实测关节角 / 已确认的绝对关节目标 |
| `eef_pose` / `action_ee` | 9 / 21 | 由实测臂关节角计算的末端位姿 / 目标末端位姿与 12 个手部目标角 |
| `fingertip_xyz` | 5 × 3 | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | 5 × 3 / 5 × 120 × 3 | 每指汇总 / 逐触点三轴读数，按当轮偏置处理后除以 255 |
| `rgb` / `depth` | H × W × 3 / H × W | 彩色相机网格上的 RGB 和深度。深度值乘 `depth_scale_m_per_unit` 得到米制 Z |
| `camera_intrinsic` / `camera_extrinsic` | 9 / 12 | 按行展开的 3 × 3 内参 / 3 × 4 基座到彩色相机的变换，方向与 Raw 外参相反 |
| `point_cloud` | N × 6 | 基座系场景 XYZ 和归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | N × 3 | 实测关节对应的基座系手部 XYZ，默认 1024 点 |
| `object_pointcloud` | 1024 × 3 | 所有任务物体合计 1024 个基座系点，点序固定 |

## 真机回放

回放按录制时的标称频率执行一段已确认的关节目标。先按[检查录制](#检查录制)设置 `episode`，用 `--info` 选段，编号从 0 开始。以下命令只检查录制、关节限位和步长，并提示末端超出工作空间的区间。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --check
```

也可用 `--rows START STOP` 选择同一段内的原始行，包含起点、不含终点。录制中断、缺少 XHand 目标或无法核实动作时不能回放。

**加 `--execute` 后通过检查即运动，无需按 B。预检和执行都不检测碰撞。** 完成[现场检查](../README.md#标定与真机准备)，确认路径畅通，并使用刚才检查的区间。各关节与首行目标相差不得超过 10°，首步还须满足限速。

```bash
python scripts/replay_episode.py "$episode" --segment 0 --execute
```

**S** 或 **Q** 停止退出，**Esc** 请求软件急停。正常结束并停稳后，可按 **H** 回位退出。
