# 导出训练集

`export_zarr.py` 读取一个 Raw 目录、一个任务目录，或多个部署会话。一次导出产生一份 Real Zarr v2。必须用 `--output` 指定新目录。建议按字段组合和数据划分分别命名，脚本拒绝覆盖已有目标。

## 先做一次小导出

第一条命令只依赖臂手状态和动作。若已运行首页示例，可直接使用生成的 `lift_cube_joints.zarr`。第二条使用场景点云，要求原始记录含 RGB-D、相机外参，以及默认去桌面所需的已记录平面。

```bash
python scripts/export_zarr.py episodes/lift_cube --output datasets/lift_cube_joints.zarr --fields joint_state action
python scripts/export_zarr.py episodes/lift_cube --config workcell.yaml --output datasets/lift_cube_dp3.zarr --preset dp3
```

外参和桌面平面从本轮 Raw 读取。更换本机标定文件不会补全旧录制。导出涉及关节或相机时，注意 `arm.feedback_hz` 和 `camera.fps` 要分别与录制值匹配。

用 `--preset` 或 `--fields` 选其一。省略时采用 `dp3`。可以显式选择 `action_ee` 研究末端动作，或只选观测检查数据质量。形状和单位见[训练字段表](trace.md)。

| 预设 | 观测 | 标签 |
| --- | --- | --- |
| `dp` | `joint_state`、`rgb` | `action` |
| `dp3` | `joint_state`、`point_cloud` | `action` |
| `flowmatch` | `joint_state`、`point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic` | `action` |
| `cordvip` | `joint_state`、`hand_pointcloud`、`object_pointcloud` | `action` |

场景点云和物体点云使用不同的配图规则，需分开导出。物体跟踪和修复数据还需[准备模板与标注](objects.md)。

## 先按整轮划分，再合并纠正片段

假设在两次示教中留出第一轮，另有一次 DAgger 会话。以下示例用关节字段，以便也能处理 `state` 录制。请将目录名换成实际来源。

```bash
RAW=episodes/lift_cube
FIX=rollouts/session_20260115_104500_000001
python scripts/export_zarr.py "$RAW" --include episode_20260115_103000_000001 \
  --fields joint_state action --output datasets/validation.zarr
python scripts/export_zarr.py "$RAW" --session fix "$FIX" --holdout datasets/validation.zarr \
  --fields joint_state action --output datasets/train.zarr
```

`--include` 可重复，普通来源用目录名，命名会话用 `fix/episode_001`。`--holdout` 从已有 Zarr 读取原始 `episode_id`，排除同一轮的全部片段，即使该轮被改过目录名。不要把同一份 Raw 以多个路径重复传入。合并前核对任务名、控制周期和所需的几何与预处理条件。

## 哪些拍会成为标签

| 选择 | 可用的录制来源 | 该拍的控制方 |
| --- | --- | --- |
| `--supervision human`，默认 | `teleop` | `teleop` |
| `--supervision human` | `dagger_intervention` | `expert` |
| `--supervision policy` | `policy_rollout` | `policy` |

导出动作时只保留回执有效的 `new` 命令。`resend` 可以参与回放，但不会重复算作监督。仅导出观测时普通录制可跳过动作回执筛选，DAgger 仍限定在有效的专家新目标上。`expert_ratio` 按全部原始控制拍计算，统计发生在视觉等观测对齐之前。

按[同一套时间规则](../runtime.md)对齐所选观测后，缺失、过期或不可用的拍会被剔除。控制权改变、保持、时序间断和被剔除的行都可能形成片段边界。训练采样窗口应在片段内构建。

## 核对导出结果

- 查看日志中的有效段数和拒绝计数。每轮明细保存在根属性 `source_metadata[来源名]["rejections"]`。`other_owner` 表示控制方不符，`hand_unconfirmed` 表示手部回执不满足要求。
- 批量处理遇到 `RawDataError` 时会回退该来源已写的数据，并将原因写入 `rejected_episodes`。显式点名或要求审核前缀的来源失败会中止导出。没有有效来源时不会发布数据集。
- 对异常结束或截断的记录，先人工检查完整前缀，确认可以使用后再指定 `--reviewed-prefix 来源名 STOP`。只考虑原始拍 `[0, STOP)`，仍执行所有逐拍检查。存在提交失败报告时必须知道失败拍，且 `STOP` 不能超过该拍。该选项不能与 `--repaired-hoi` 同用。

**一个六拍例子**　若第 1 拍是重发，第 3 拍缺少及时手部确认，其余拍为有效示教且观测齐全，回放可以取 `[0, 3)` 和 `[4, 6)`。动作训练保留 `[0, 1)`、`[2, 3)`、`[4, 6)` 三段，共四行。下一页用同样的段索引找回任意一行。

[反查原始控制拍](trace.md) · [筛选实现](../../dexmani_real/datasets/training/zarr_dataset.py) · [实验手册](../README.md)
