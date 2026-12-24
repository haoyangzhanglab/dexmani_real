[DexMani Real](../README.md) / 04

# 从控制拍构建训练样本

训练样本回答一个问题。给定下发动作前能够得到的观测，这一拍提交了什么目标？因此 `joint_state` 和 `action` 虽然都是 19 维，前者来自实测反馈，后者来自通过审核的设备目标。若用下一拍的实测值替代目标，标签里就会混入机械臂和手指的响应滞后。

## 导出第一份数据集

先用关节观测和动作核实数据来源。输入可以是单条 Raw，也可以是直接包含 `episode_*` 子目录的任务目录。输出路径必须还不存在。

```bash
export DATASET=datasets/pick_joint.zarr
python scripts/export_zarr.py episodes/pick --fields joint_state action --output "$DATASET"
```

检查终端报告的保留行数、段数与剔除原因。[导出器](../dexmani_real/datasets/training/export.py)先写暂存目录，通过一致性检查后才发布。默认批量导出可跳过不合格的 Raw。需要严格复现选定清单时，给每一条来源传 `--include SOURCE_ID`，其中任一条不合格都会中止本次导出。

### 六拍示例

下面是一份模拟录制的实际导出结果。六拍都通过臂手回执检查，控制拍 2 重发上一目标，控制拍 4 开始了新的 `generation`。所有行号从 0 开始。

| Raw 行 | 命令 | 回放候选段 | 训练段 | Zarr 行 |
| --- | --- | --- | --- | --- |
| 0 | 新目标 | 0 | 0 | 0 |
| 1 | 新目标 | 0 | 0 | 1 |
| 2 | 重发 | 0 | 剔除 | — |
| 3 | 新目标 | 0 | 1 | 2 |
| 4 | 新目标 | 1 | 2 | 3 |
| 5 | 新目标 | 1 | 2 | 4 |

回放有两段 `[0, 4)` 和 `[4, 6)`。训练去掉重发后，Raw 行 1 和 3 不能拼成相邻动作，行 3 和 4 也不能跨越原有中断。最终得到三段，长度分别为 2、1、2。

- 根属性 `source_row_ranges` 保存 Raw 半开区间 `[[0, 2], [3, 4], [4, 6]]`。
- `meta/episode_ends` 保存写入 Zarr 后的累计结束位置 `[2, 3, 5]`。
- 根属性 `source_episodes` 为每一段给出来源名，同一次录制可以出现多次。

### 从任意训练行查回录制

导出后在同一终端运行以下 Python 代码。例子选中间一行，在上面的数据里会找到 Zarr 行 2 对应 Raw 行 3。

```python
import os

import numpy as np
import zarr

root = zarr.open_group(os.environ["DATASET"], mode="r")
ends = root["meta/episode_ends"][:]
row = int(ends[-1]) // 2
segment = int(np.searchsorted(ends, row, side="right"))
start = int(ends[segment - 1]) if segment else 0
source = root.attrs["source_episodes"][segment]
left, right = root.attrs["source_row_ranges"][segment]
raw_row = left + row - start
assert left <= raw_row < right
print(source, raw_row, root.attrs["source_metadata"][source]["rejections"])
print(root["data/joint_state"][row], root["data/action"][row])
```

## 换观测前先选监督来源

[监督筛选](../dexmani_real/datasets/training/selection.py)按录制来源和实际提交者共同选行。选了 `action` 或 `action_ee` 后，每一行都需要有效臂手回执，重发和保持均不作新标签。

| Raw 的 `collection_source` | 导出参数 | 保留的新动作 |
| --- | --- | --- |
| `teleop` | `--supervision human`，默认 | `teleop` |
| `dagger_intervention` | `--supervision human` | `expert` |
| `policy_rollout` | `--supervision policy` | `policy` |

只导出观测时，普通录制不依赖动作回执。DAgger 仍限于专家实际控制的有效行。不能把整轮混合控制状态算作人工示范，也不能用 `--supervision policy` 提取 DAgger 中的自主段。

## 选择字段

`--preset` 和 `--fields` 二选一。省略时使用 `dp3`。预设只决定导出的字段集合，模型由训练端选择。

| 预设 | 除 `joint_state` 和 `action` 外的字段 |
| --- | --- |
| `dp` | `rgb` |
| `dp3`、`maniflow` | `point_cloud` |
| `flowmatch`、`sat`、`dqrise` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic` |
| `cordvip` | `hand_pointcloud`、`object_pointcloud` |

```bash
python scripts/export_zarr.py --preset flowmatch --print-config
python scripts/export_zarr.py --fields eef_pose fingertip_xyz finger_tactile_force action_ee --print-config
```

### 单帧的形状与单位

以下形状省略时间维。所有位置以米为单位，关节角用弧度。臂手拼接顺序是 7 个臂关节在前，12 个手关节按 SDK 顺序在后。

| 字段 | 单帧形状 | 表达的量 |
| --- | --- | --- |
| `joint_state`、`action` | `(19,)` | 对齐后的实测关节角、已提交的绝对关节目标 |
| `eef_pose` | `(9,)` | 实测臂关节正向运动学得到的基座系位置和旋转 |
| `action_ee` | `(21,)` | 对已提交的臂目标做正向运动学，拼上 12 个手部目标角 |
| `fingertip_xyz` | `(5, 3)` | 从拇指到小指的基座系指尖位置 |
| `finger_tactile_force`、`taxel_tactile_force` | `(5, 3)`、`(5, 120, 3)` | 每指聚合或逐触点的三分量读数，按 SDK 数值除以 255，不标作牛顿 |
| `rgb`、`depth` | `(H, W, 3)`、`(H, W)` | 校正后的彩色图和投影到彩色网格的深度。深度为 `uint16`，乘根属性 `depth_scale_m_per_unit` 得到米 |
| `camera_intrinsic`、`camera_extrinsic` | `(9,)`、`(12,)` | 行优先展平的彩色相机内参和基座到彩色相机的 `[R \| t]` |
| `point_cloud` | `(N, 6)` | 基座系场景 XYZ 和归一化到 0 至 1 的 RGB，点数看 `pointcloud.num_points` |
| `hand_pointcloud`、`object_pointcloud` | `(M, 3)`、`(1024, 3)` | 基座系模板点，手部点数看 `hand_num_points`，物体点数在任务内合计 |

[末端旋转编码](../dexmani_real/geometry/pose.py)依次拼接旋转矩阵的第一列和第二列。注意相机变换的方向。Raw 保存 `camera_T_xarm_base_from_color`，即彩色相机到基座。[导出外参](../dexmani_real/geometry/camera.py)取逆变换，供模型把基座系点投回图像。

## 一拍观测如何对齐

[在线和离线共用的算法](../dexmani_real/observations/alignment.py)按本次选定的字段确定需要哪些流。新增一种模态可能改变原有字段的数值和最终保留的行数。

1. **确定可见范围。** 每路只读到本拍冻结的序号，最后一个样本在 `cutoff_ns` 时必须已经可用。离线读取完整文件也不能提前看后续样本。
2. **选择参考时刻。** 在所需流的最新可见来源时间中取较早者。单独的 RGB 或深度用各自的时钟，场景云使用配对的 RGB-D 帧，物体云锁定跟踪所引用的相机帧。
3. **计算观测。** 关节在参考时刻两侧做线性插值，跨度不得超过对应反馈周期的两倍，不做外推。触觉沿用参考时刻之前最近有效的各指读数，每指保留自己的来源时间。
4. **检查时效和分段。** 必需样本过期、关节没有插值区间或场景云为空时，默认剔除这行并断段。`--strict-missing` 将这类缺失升级为整条 Raw 拒收，并不改变动作回执规则。

例如控制拍截止于 110 ms，已可见的臂反馈在 60、100 ms，最新手反馈在 90 ms。只取关节时，参考时刻是 90 ms，臂关节使用 60 和 100 ms 的样本插值。若再加入 80 ms 的相机帧，参考时刻可能提前到 80 ms，手部也要有能覆盖 80 ms 的历史。对比模态消融实验时应同时核对 `source_row_ranges`。

## 固定训练与评估边界

- 用 `--holdout PATH.zarr` 按 Raw 内部的 `episode_id` 排除整轮，避免同轮的不同片段落入训练集和留出集。换目录名不会生成新身份。
- 对有中断记录的 Raw，人工核实完整前缀后才可指定 `--reviewed-prefix SOURCE_ID STOP`。只使用 `[0, STOP)`，不能越过首个失败提交，也不能与 `--repaired-hoi` 混用。该选项不授权回放。
- 同一数据集的任务名和控制周期要一致，视觉尺寸、深度比例和需要去桌面的标定也要分别一致。检查 `rejected_episodes`、`excluded_episodes`、`source_metadata` 和 `data_processing`，记录实际入选的来源与处理条件。

需要分析某个检查点时，[iter_action_windows](../dexmani_real/policies/evaluation.py)按来源名或唯一录制身份读取段内评估窗口，返回段号、Raw 行、观测和目标。段尾真实目标可能短于模型预测长度，比较时只使用有标签的部分。

下一步 · [运行策略与采集人工纠正](rollout.md) · [准备模板与跟踪物体](hoi.md)
