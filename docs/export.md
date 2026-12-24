# 把录制做成训练集

[返回首页](../README.md) · [审查录制](recordings.md) · [字段与时序](data-model.md) · [策略部署](deployment.md)

先写下实验要预测的动作、允许学习的控制者和部署时能提供的观测。选定这些条件后再导出。所有示例都离线执行，输出目录必须尚未存在。

## 先用最少的字段确认数据来源

```bash
python scripts/export_zarr.py episodes/move_block \
  --fields joint_state action --supervision human \
  --output datasets/move_block_joints.zarr
```

输入可以是单个已发布的 Raw 目录，也可以是它的上级目录。程序只枚举直接子目录中的 `episode_*`。省略 `--output` 时，默认用 `datasets/<目录名>.zarr`，单条录制按上级目录命名。

| 带动作的导出 | 接受的 Raw 来源 | 保留的动作 |
| --- | --- | --- |
| `--supervision human`，默认 | `teleop`、`dagger_intervention` | 普通示教的 `teleop` 和接管期间的 `expert` |
| `--supervision policy` | `policy_rollout` | 纯策略会话中的 `policy` |

两种监督都要求新提交、臂手回执完整且顺序正确，排除重发和受过流影响的动作。DAgger 中由策略控制的拍不能用 `--supervision policy` 导出。若只选观测字段，普通示教和纯策略录制无需动作回执，DAgger 仍只保留已确认的人工新动作区间。

## 按模型选择字段

`--preset` 与 `--fields` 二选一。预设都包含 `joint_state` 与 `action`。显式列字段时请把需要的动作一并写上。

| 预设 | 另含字段 | 录制或处理条件 |
| --- | --- | --- |
| `dp` | `rgb` | 可解码的彩色帧与相机参数 |
| `dp3`，默认 | `point_cloud` | RGB-D、外参，启用去桌面时还要录制中的平面参数 |
| `flowmatch` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic` | 场景点云和相机几何均可用 |
| `cordvip` | `hand_pointcloud`、`object_pointcloud` | 手部模板、在线物体流或[离线标注](objects.md) |

```bash
python scripts/export_zarr.py episodes/move_block --config workcell.yaml \
  --preset dp3 --output datasets/move_block_scene.zarr

python scripts/export_zarr.py episodes/move_block \
  --fields joint_state eef_pose fingertip_xyz action action_ee \
  --output datasets/move_block_fk.zarr
```

第二个示例在同一组已确认目标上生成关节与末端两种标签。`action_ee`、`eef_pose` 和指尖字段需要[几何依赖](environment.md)。若第一条命令丢掉更多拍，先查图像时间和点云有效性。导出按所选模态重新对齐，不能靠相同行号拼接两份数据集。

## 合并多次会话并留出验证数据

`--session NAME DIR` 可重复。主目录下的来源名就是子目录名，额外会话带上 `NAME/` 前缀。下例假设两次采集的任务名、频率和字段配置一致，且主目录中还有其他可训练的录制。

```bash
python scripts/export_zarr.py episodes/move_block \
  --include episode_20261224_140000 --fields joint_state action \
  --output datasets/validation.zarr

python scripts/export_zarr.py episodes/move_block \
  --session correction rollouts/session_20261224_150000 \
  --holdout datasets/validation.zarr --fields joint_state action \
  --output datasets/train.zarr
```

- `--include` 只取指定来源，`--exclude` 排除指定来源。两者都可重复，不能混用。按上例，纠正会话的首轮可写为 `--include correction/episode_001`。
- `--holdout` 读取已有 Real v2 Zarr 的 `episode_id`，排除来自同一 Raw 的所有片段。目录改名不会改变这个标识。同一份导出也不能重复加入同一条 Raw。
- 检查任务名、控制周期、图像尺寸和深度比例。去桌面时还要核对录制中的平面。不同工位若采用了不同处理参数，分别导出并核对 `data_processing`。

## 处理缺帧与中断

普通批量导出对缺少所选观测或场景点云无效的拍进行剔除，剩余行重新分段。`--strict-missing` 将这类缺失提升为整条 Raw 拒收。动作回执和控制者筛选仍然逐拍进行。

遇到 Raw 输入错误时，导出器撤回该条已写入的行，记录原因后继续。用 `--include` 或 `--reviewed-prefix` 点名的来源必须成功。磁盘写入失败、计算错误或没有可用片段会使导出失败。成品在临时目录通过一致性检查后才发布。

**中断录制默认拒收。** 仅当人工复核已确认从第 0 拍起的完整前缀可以使用时，指定排他上界。例如确认前 80 拍可用，且已知失败拍号不小于 80，可执行下例。

```bash
python scripts/export_zarr.py episodes/move_block \
  --include episode_20261224_141500 \
  --reviewed-prefix episode_20261224_141500 80 \
  --fields joint_state action --output datasets/reviewed.zarr
```

`STOP` 必须在录制长度内。有提交失败报告却无法定位失败拍时，禁止选取前缀。正常结束的录制不接受此选项。前缀仍要通过每拍检查，不能与 `--repaired-hoi` 合用，也不会改变[回放限制](recordings.md)。

## 交给训练前读一次清单

```python
import numpy as np

from dexmani_real.datasets.training.zarr_dataset import open_real_zarr

root = open_real_zarr("datasets/move_block_joints.zarr")
print(root.attrs["task_name"], root.attrs["dt"], root.attrs["fields"])
print("各段长度", np.diff(np.r_[0, root["meta/episode_ends"][:]]))
for key in ("excluded_episodes", "rejected_episodes", "source_metadata"):
    print(key, root.attrs[key])
```

确认 `format=dexmani.real.canonical`、`schema_version=2`。`data/` 下各字段第一维相同，`meta/episode_ends` 最后一项等于总行数。结合预期的观测历史和预测长度，检查有多少片段能提供足够长的连续窗口。`source_metadata` 中的 `expert_ratio` 是人工确认新动作占整轮控制拍的比例，在观测对齐筛选前统计。`rejections` 记录最终剔除原因。

[来源和监督筛选](../dexmani_real/datasets/training/zarr_dataset.py) · [样本构造](../dexmani_real/datasets/training/samples.py) · [写入与发布](../dexmani_real/datasets/training/export.py)
