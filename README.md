# DexMani Real

用 VR 示教驱动 xArm7 和右手 XHand，采集关节、触觉与 RGB-D 数据，构建训练集，再把训练好的策略带回同一工位。策略执行时可以用 VR 接管，把人工纠正片段加入下一轮训练。

一个实验以一次操作记录（episode）为单位。原始记录保留设备各自的采样频率，训练集按控制拍对齐。要判断某一拍发生了什么，可以从训练行一路查回当时可见的观测、发出的目标和设备回执。

| 手头有什么 | 可以做什么 | 得到什么 |
| --- | --- | --- |
| 一套新工位 | [配置环境](docs/setup.md) → [标定](docs/lab/calibrate.md) → [录一轮示教](docs/lab/teleop.md) | Raw v2 目录，含 HDF5 和可选的无损 MP4 |
| 已录好的 episode | [查看与回放](docs/lab/replay.md) · [按训练字段导出](docs/data/export.md) | 可回放区间、Real Zarr v2 训练集 |
| 一份训练集 | [追溯任意一行](docs/data/trace.md) · [理解时间对齐](docs/runtime.md) | 每行的原始出处、监督来源和动作含义 |
| 已训练的检查点 | [部署策略与人工接管](docs/lab/deploy.md) | 会话结果、可选的轨迹和纠正数据 |

模型训练在独立项目 `dexmani_policy` 中进行。本仓库负责导出训练数据以及加载检查点做真机推理。只需处理已有数据时，可以完全离线工作。

## 先在离线环境试一次

在仓库根目录、独立的 Python 3.10 环境中运行。以下命令只安装基础依赖并打印导出配置，无需设备或数据。

```bash
python -m pip install -e .
python scripts/export_zarr.py episodes/lift_cube --output datasets/lift_cube_dp3.zarr --preset dp3 --print-config
```

已有示教数据时，将 `EP` 和任务目录换成本机路径。先查看一轮概况，再从同任务目录导出关节状态和动作。输出路径需尚未存在。

```bash
EP=episodes/lift_cube/episode_20260115_103000_000001
python scripts/visualize_episode.py "$EP" --info
python scripts/export_zarr.py episodes/lift_cube --output datasets/lift_cube_joints.zarr --fields joint_state action
```

## 上机前分清命令的作用

- `--print-config` 用于检查配置合并结果。策略脚本的 `--check` 可以进一步离线核对模型所需的动作、观测和预处理。
- `replay_episode.py` 默认做离线预检。加上 `--execute` 后会直接执行选中的轨迹。
- `--record none` 只关闭录制。遥操作和策略仍能驱动真机。启动前请完成[工位检查](docs/lab/calibrate.md)，确认硬件急停可用。

[实验手册](docs/README.md) · [16 个脚本的用法](scripts/readme.md) · [配置预设](dexmani_real/configs/presets/)
