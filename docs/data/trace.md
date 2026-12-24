# 从训练行追到原始记录

要回答“模型在这一行看到了什么，标签是谁发出的，设备有没有确认”，需要先定位原始控制拍。训练集中的段、Raw 的拍和设备的样本各有自己的索引。

## 一行怎样定位

Real Zarr v2 根属性包含 `format = dexmani.real.canonical`、`schema_version = 2`、`task_name`、秒为单位的 `dt`、`fields` 和 `data_processing`。每个特征存于 `data/<字段名>`，首维都是训练行。

1. `meta/episode_ends` 存各连续段的累计结束位置，不包含结束行。一轮 Raw 可以产生多段。
2. 同一段编号对应根属性中的 `source_episodes` 和 `source_row_ranges`，给出来源名及 Raw 区间 `[start, stop)`。
3. 段内偏移加上 `start` 得到原始拍号。再用 `source_metadata` 中的 `episode_id` 核对身份，避免读错同名目录。

以上一页的六拍例子为例，段结束位置为 `[1, 2, 4]`。训练行 2 是第三段第一行，对应 Raw 第 4 拍。

## 可运行的反查示例

先按[导出示例](export.md)生成 `datasets/lift_cube_joints.zarr`。从项目根目录运行下面的 Python 代码，修改 `i` 即可检查任意一行。若读取合并后的 `train.zarr`，请同时更新 `roots` 中的会话别名与路径。

```python
from pathlib import Path

import numpy as np
import zarr

from dexmani_real.configs.real import load_config
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.observations.alignment import align_observation
from dexmani_real.observations.spec import ObservationSpec

z = zarr.open_group("datasets/lift_cube_joints.zarr", mode="r")
roots = {"": Path("episodes/lift_cube"), "fix": Path("rollouts/session_20260115_104500_000001")}
i = 0
ends = z["meta/episode_ends"][:]
assert 0 <= i < ends[-1]
seg = int(np.searchsorted(ends, i, side="right"))
offset = i - (int(ends[seg - 1]) if seg else 0)
source = z.attrs["source_episodes"][seg]
start, stop = z.attrs["source_row_ranges"][seg]
tick = start + offset
assert start <= tick < stop
alias, _, name = source.rpartition("/")

with RawEpisodeReader(roots[alias] / name) as raw:
    assert raw.episode_id == z.attrs["source_metadata"][source]["episode_id"]
    assert raw.replayable[tick]
    cmd = raw.actions[tick]
    target = raw.targets[tick].astype(np.float32)
    np.testing.assert_array_equal(z["data/action"][i], target)
    print(source, tick, cmd["source"], cmd["kind"])
    print("请求", cmd["request"][:cmd["request_size"]])
    print("提交目标", target)
    print("臂发布时间、首次伺服成功、手确认时间",
          cmd["arm_published_ns"], cmd["servo_ok"], cmd["hand_confirmed_ns"])

    spec = ObservationSpec(("joint_state",))
    streams = {key: raw.stream(key) for key in spec.streams}
    row = align_observation(raw.ticks[tick], streams, spec, load_config(), hoi_sequence=None)
    measured = np.concatenate([row.values["arm_qpos"], row.values["hand_qpos"]])
    np.testing.assert_array_equal(z["data/joint_state"][i], measured.astype(np.float32))
    print("参考时间", row.reference_ns, "实测关节", measured)
```

前半段的索引方法适用于所有字段组合。动作断言要求导出了 `action`。末尾的观测复算针对默认配置、只有 `joint_state` 一种观测的导出。加入图像等输入后要用完整的观测集合和导出时的配置重新对齐，详见[时间规则](../runtime.md)。

## 训练字段表

形状省略训练行维度。臂手向量按 xArm7 的 7 个关节、XHand SDK 的 12 个关节排列，角度用弧度。末端取组合模型的 `custom_eef_link`，位姿采用基座系位置（米），后接旋转矩阵第一列、第二列，各 3 个数。

| 字段 | 单行形状 | 来源与约定 |
| --- | --- | --- |
| `joint_state` | `(19,)` | 动作前对齐的实测关节 |
| `action` | `(19,)` | 满足回执条件的绝对关节目标 |
| `eef_pose` | `(9,)` | 用实测臂关节做正运动学 |
| `action_ee` | `(21,)` | 用已提交臂目标做正运动学，再拼接 12 个手部目标 |
| `fingertip_xyz` | `(5, 3)` | 基座系下实测关节对应的指尖位置，顺序见 `fingertip_link_names` |
| `finger_tactile_force` | `(5, 3)` | 每指三轴汇总读数，按 SDK 数值除以 255 缩放 |
| `taxel_tactile_force` | `(5, 120, 3)` | 每指 120 个触觉单元，同样缩放，不能直接当作牛顿 |
| `rgb` | `(H, W, 3)` | 彩色针孔图像，RGB 顺序，`uint8` |
| `depth` | `(H, W)` | 投影到彩色针孔图像的 Z 深度，`uint16` 乘 `depth_scale_m_per_unit` 得米。仅供离线导出 |
| `camera_intrinsic` | `(9,)` | 彩色相机 3×3 内参，按行展开 |
| `camera_extrinsic` | `(12,)` | 基座到彩色相机的 3×4 矩阵 `[R \| t]`，按行展开。与 Raw 保存的方向相反 |
| `point_cloud` | `(N, 6)` | 基座系 XYZ（米）与归一化 RGB，默认 1024 点 |
| `hand_pointcloud` | `(N, 3)` | 按实测关节变换的手部模板，点数由 `hand_num_points` 决定 |
| `object_pointcloud` | `(1024, 3)` | 基座系物体模板点，所有物体合计 1024 点 |

## 打开 Raw v2 时看哪里

`episode.json` 提供最终结束信息。`data.h5` 的 `meta` 属性保存录制身份、任务、频率、配置、关节顺序和动作语义。其余数据按用途读取。

| 路径 | 适合回答的问题 |
| --- | --- |
| `control/ticks` | 本拍何时计划、何时采集，决策时有哪些可见样本，是否跳过 |
| `control/commands` | 原始请求、限速或 IK 后的提交目标、发布与确认时刻、SDK 返回码 |
| `control/events` | 何时离合、切换控制或发生其他事件 |
| `streams/arm`、`streams/hand`、`streams/overcurrent` | 设备实际反馈和独立过流告警 |
| `streams/vr`、`streams/cloud` | 可选的 VR 追踪与在线物体点云 |
| `streams/camera`、`streams/depth`、外部 `rgb.mp4` | 双通道帧号、时间、原生深度和无损彩色帧 |

保持命令可以发生在两拍之间，不能直接用拍号索引 `control/commands`。`RawEpisodeReader.actions` 将位置命令映射回每拍。

读触觉通道时向读取器传入 `tactile=("aggregate", "dense")`。五指依次为拇指、食指、中指、无名指和小指。混合不同轮次前检查 `source_metadata` 中的 `tactile_calibration`，分别核对标定是否完成以及偏置是否生效。

深度逐相机行存为原生 `uint16`。彩色帧由 `libx264rgb` 以 `crf=0` 编码，重复的 `color_frame_number` 只编码一次。用 `RawEpisodeReader.iter_camera_frames()` 按引用关系配对图像，按视频帧序号直接与深度或控制拍配对会错位。

[Raw 读取器](../../dexmani_real/datasets/raw/reader.py) · [动作定义](../../dexmani_real/actions.py) · [观测定义](../../dexmani_real/observations/spec.py) · [实验手册](../README.md)
