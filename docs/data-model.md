# 从一行训练数据反查原始命令

[返回首页](../README.md) · [录制审查](recordings.md) · [训练集制作](export.md)

Zarr 的一行把**动作前可见的观测**和**本拍已提交且有回执的目标**配在一起。若关节状态和动作不同，先确认它们各自来自哪一个时刻，再判断是否有跟踪误差。

## 六拍为什么只剩三行

以下是一次离线导出的合成 Raw v2 示例。录制来源为 `dagger_intervention`，频率 16 Hz，导出字段为 `joint_state action`，监督来源为 `human`。样例用于解释分段，仓库不附带这条录制。

| Raw 拍号 | 命令 | 回放候选段号 | 导出结果 |
| --- | --- | --- | --- |
| 0 | 人工新目标 | 0 | Zarr 第 0 行 |
| 1 | 人工重发上一目标 | 0 | `resend` |
| 2 | 人工新目标 | 0 | Zarr 第 1 行 |
| 3 | 人工新目标，手部回执未确认 | 无 | `hand_unconfirmed` |
| 4 | 人工新目标 | 1 | Zarr 第 2 行 |
| 5 | 策略新目标 | 2 | `other_owner` |

回放候选区间为 `[0, 3)`、`[4, 5)`、`[5, 6)`。导出后 `source_row_ranges` 为 `[[0, 1], [2, 3], [4, 5]]`，`meta/episode_ends` 为 `[1, 2, 3]`。同一条 Raw 贡献了三个单行片段。把这三行连起来做三步预测会跨过两次中断。

## 在自己的数据上反查

下面的例子使用[首页](../README.md)导出的 `datasets/first.zarr`，`i` 为从 0 开始的全局行号。`episode_ends` 存每段在 Zarr 中的排他结束位置，`source_row_ranges` 存同一段在 Raw 中的半开区间。

```python
from pathlib import Path

import h5py
import numpy as np

from dexmani_real.datasets.training.zarr_dataset import open_real_zarr

root = open_real_zarr("datasets/first.zarr")
i = 0
ends = root["meta/episode_ends"][:]
assert 0 <= i < ends[-1]
j = int(np.searchsorted(ends, i, side="right"))
base = int(ends[j - 1]) if j else 0
source = root.attrs["source_episodes"][j]
tick = root.attrs["source_row_ranges"][j][0] + i - base
print(source, tick, root["data/joint_state"][i])

with h5py.File(Path("episodes/move_block") / source / "data.h5", "r") as raw:
    assert raw["meta"].attrs["episode_id"] == root.attrs["source_metadata"][source]["episode_id"]
    commands = raw["control/commands"][:]
    rows = commands[commands["tick"] == tick]
    print(rows[["source", "kind", "stage", "servo_ok", "hand_confirmed_ns"]])
    (cmd,) = rows[rows["kind"] == b"new"]
    target = np.r_[cmd["arm_target"], cmd["hand_target"]]
    np.testing.assert_allclose(root["data/action"][i], target.astype(np.float32))
```

若导出时用了 `--session day1 DIR`，来源名形如 `day1/episode_001`。将示例中的路径换成 `DIR/episode_001/data.h5`。会话名只在导出时赋予，`episode_id` 才是录制自身携带的标识。

## 回执能说明什么

`data.h5` 的 `meta` 属性保存 `schema_version`、`control_hz`、关节名、单位和 `effective_parameters`。`control/ticks` 每行是一拍，`control/events` 记录离合、重建锚点等事件。`control/commands` 包括拍间的 `arm_hold` 和 `hand_hold`，一拍可能有多条记录。用 `tick` 关联，直接用拍号索引命令数组可能读到另一条命令。

| 待确认的问题 | 证据 |
| --- | --- |
| 控制器原本想做什么 | `source`、`request[:request_size]`。策略还有 `request_slot` 和 `action_index` |
| 最终给设备什么目标 | `kind`、`stage`、`arm_target`、`hand_target`。求解、限速、重发都可能改变结果 |
| 机械臂有没有接受首次伺服 | `arm_published_ns` 是目标发布时间。结合 `arm_taken_ns`、`servo_started_ns`、`servo_returned_ns`、`servo_ok` 查看首次伺服 |
| 手部写入是否得到确认 | 按尝试次序查看 `sdk_started_ns`、`sdk_reply_ns`、`sdk_codes` 及最终 `hand_confirmed_ns` |
| 关节最后移到了哪里 | 查看 `streams/arm` 和 `streams/hand` 后续实测 `qpos`。首次伺服成功、SDK 写入确认均不能证明已到位 |

训练集将上述语义记作 `observation_timing=before_action`、`action_semantics=submitted_joint_target`。`action_ee` 也从已提交关节目标做正运动学得到，不能直接用 VR 请求或网络原始输出替换。

## 哪些样本在本拍可见

[对齐逻辑](../dexmani_real/observations/alignment.py)使用主机单调时钟，单位为纳秒。`planned_ns` 是计划时刻，`control_ns` 是本拍控制时刻。每路 `timestamp_ns` 表示来源时间，`available_ns` 表示可读取时间。离线处理沿用该拍的 `cutoff_ns` 和各流序号，不使用之后才发布的样本。

1. 根据所选字段确定依赖的设备流。共同参考时间受各路最新可见样本约束。增加一种模态可能改变同拍的对齐关节值。
2. 关节优先取精确时间匹配，否则要求前后样本夹住参考时刻，两端间隔至多两个反馈周期。触觉取截至参考时间已有效的各指缓存，按最旧一指检查时效。
3. 图像按所需通道时间选邻近帧，等距取较新帧。组合使用彩色与深度时还要检查同步。物体跟踪锁定对应的相机序号。
4. `slot` 标记计划拍位，`generation` 标记连续性变化。导出时结合[回执和分段规则](../dexmani_real/datasets/raw/actions.py)以及所选模态的有效性重新划分片段。

**复查 IK 或限速时，请再看控制用的反馈序号。** [观测快照](../dexmani_real/observations/snapshot.py)用 `arm_sequence` 和 `hand_sequence` 限定模型输入能看到的历史。随后读取的最新实测序号记在 `control_arm_sequence` 和 `control_hand_sequence`。两次读取之间设备可能发布新反馈。要还原求解起点，按后两个序号查原生流。

## 每帧字段与坐标

下表省略时间维。关节拼接顺序固定为 xArm7 的 7 轴、XHand SDK 的 12 轴，单位 rad。五指从拇指到小指。位置用米。末端 9 维编码依次是基座系 XYZ、旋转矩阵第一列、第二列。

| 字段 | 单帧形状 | 内容 |
| --- | --- | --- |
| `joint_state` / `action` | `(19,)` | 对齐实测 / 已提交绝对关节目标 |
| `eef_pose` / `action_ee` | `(9,)` / `(21,)` | 实测末端 / 目标末端 9 维加 12 个手关节目标 |
| `fingertip_xyz` | `(5, 3)` | 基座系指尖位置 |
| `finger_tactile_force` / `taxel_tactile_force` | `(5, 3)` / `(5, 120, 3)` | 每指合力 / 分布力，SDK 数值已除以 255，不能直接当作牛顿 |
| `rgb` / `depth` | `(H, W, 3)` / `(H, W)` | 彩色针孔网格上的 uint8 RGB / uint16 光轴深度，深度乘 `depth_scale_m_per_unit` 得米 |
| `camera_intrinsic` / `camera_extrinsic` | `(9,)` / `(12,)` | 彩色内参 3×3 / 基座到彩色相机的 3×4 矩阵，按行展平 |
| `point_cloud` | 默认 `(1024, 6)` | 基座系 XYZ 与范围 0 到 1 的 RGB，场景每帧重新采样 |
| `hand_pointcloud` / `object_pointcloud` | 默认 `(1024, 3)` / 固定 `(1024, 3)` | 基座系手部与物体模板点，保留模板点序 |

**相机外参方向最易混淆。** Raw 保存彩色相机到基座的变换。导出的 `camera_extrinsic` 取其逆变换的前三行，可直接把基座系点变到彩色相机系。Raw 的 `streams/depth` 保留原生深度网格，导出时才投影到彩色网格。

[Raw 字段](../dexmani_real/datasets/raw/schema.py) · [动作语义](../dexmani_real/actions.py) · [观测特征](../dexmani_real/observations/features.py) · [相机投影](../dexmani_real/geometry/camera.py) · [位姿编码](../dexmani_real/geometry/pose.py)
