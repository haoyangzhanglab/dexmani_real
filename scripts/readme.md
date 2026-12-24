# 实验脚本速查

在**仓库根目录**运行以下命令。首次使用请按[环境与配置](../docs/setup.md)安装依赖并准备 `workcell.yaml`。示例中的 `lift_cube`、录制目录和检查点路径请换成自己的实验数据。

所有脚本支持 `--help`。除 [hoi/prepare_task.py](hoi/prepare_task.py) 直接读取任务目录外，其余脚本都支持 `--config` 和 `--print-config`。预览配置时也要提供必填参数。以下命令不连接设备，也不读取录制目录。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml --print-config
python scripts/export_zarr.py episodes/lift_cube --output datasets/lift_cube_dp3.zarr --preset dp3 --print-config
```

## 已有录制，先离线检查

把 `EP` 指向包含 `data.h5` 和 `episode.json` 的单轮 Raw v2 目录。有 RGB-D 时，彩色帧在无损 `rgb.mp4` 中，深度在 `data.h5` 中。

```bash
EP=episodes/lift_cube/episode_20260115_103000_000001
python scripts/visualize_episode.py "$EP" --info
python scripts/replay_episode.py "$EP" --config workcell.yaml --segment 0
```

- [visualize_episode.py](visualize_episode.py) 用 `--info` 查看结束原因、动作回执和候选段。包含 RGB-D 和手部数据时，去掉 `--info` 可用 Rerun 查看。用 `--max-frames 120` 限制在前 120 个控制拍，时间轴保留各通道的来源时间。
- [replay_episode.py](replay_episode.py) 默认只做离线预检。按摘要选择从 0 开始的段号，或用 `--rows 12 28` 选择同一段内的第 12 至 27 拍。两种选法互斥。**加 `--execute` 会直接启动真机回放**，执行前请阅读[回放流程](../docs/lab/replay.md)。

## 导出训练集

[export_zarr.py](export_zarr.py) 接受单轮 Raw 目录或包含多轮录制的任务目录，输出到尚不存在的 Real Zarr v2 目录。

```bash
python scripts/export_zarr.py episodes/lift_cube --config workcell.yaml \
  --fields joint_state action --output datasets/lift_cube_joints.zarr
```

`joint_state` 是动作前的实测关节角，`action` 是通过回执检查的关节目标。导出默认使用人工监督，DAgger 只取接管期间已确认的专家新动作。导出纯策略动作时用 `--supervision policy`。

也可以将 `--fields joint_state action` 换成下列任意一个预设。多会话合并、留出集划分和中断录制的处理见[导出指南](../docs/data/export.md)。

| 预设 | 在关节状态和动作之外还包含 |
| --- | --- |
| `--preset dp` | RGB |
| `--preset dp3`（默认） | 场景点云，需要 RGB-D、外参以及启用去桌面时的平面标定 |
| `--preset flowmatch` | 场景点云、RGB、相机内外参 |
| `--preset cordvip` | 固定点序的手部点云和物体点云 |

## 检查设备与标定工位

**以下入口会访问设备或接收实时数据。** 操作前核对[工位配置、负载与硬件急停](../docs/lab/calibrate.md)。每次只启动所需的脚本。标定文件统一读写到 `environment.calibration_dir`。

| 脚本 | 默认行为与常用操作 |
| --- | --- |
| [tools/check_xhand.py](tools/check_xhand.py) | 连接 XHand，打印关节角与指尖触觉。加 `--move` 会执行整套测试手势 |
| [tools/view_realsense.py](tools/view_realsense.py) | 预览 RGB-D。`P` 开关点云，`S` 切换原始和处理后点云 |
| [keyboard_jog.py](keyboard_jog.py) | 控制机械臂点动，`R` 请求回位。只点动机械臂时在 YAML 中设置 `hand.enabled: false` |
| [calibrate_camera.py](calibrate_camera.py) | 控制机械臂点动，空格采样，`Enter` 求解。合格后按序列号更新 `cameras.json` |
| [calibrate_table_plane.py](calibrate_table_plane.py) | 读取相机外参，在空桌面采集深度，确认后写入 `table_plane.json` |
| [calibrate_vr_heading.py](calibrate_vr_heading.py) | 默认使用头显朝向，`--ref wrist` 改用手腕。结果写入 `vr_transform.json` |

## 录制示教与部署策略

在 YAML 中设置每轮时限 `run.max_duration_s`、策略轮数 `run.num_episodes` 和推理设备 `run.device`。三个入口共用 `--output` 和 `--record`。`rgbd` 保存含图像的 Raw，`state` 保存不含图像的 Raw，`none` 关闭 Raw 录制。**关闭录制仍会控制真机。** 策略需要的相机也会照常启动。

| 入口 | 默认录制 | 默认输出目录 |
| --- | --- | --- |
| [collect_teleop.py](collect_teleop.py) | `rgbd` | `episodes/<任务名>/episode_<时间戳>/` |
| [run_policy.py](run_policy.py) | `none` | `rollouts/session_<时间戳>/` |
| [run_policy_with_dagger.py](run_policy_with_dagger.py) | `rgbd`，也可选 `state` | `rollouts/session_<时间戳>/` |

**示教会连接真机。** 完成[VR 示教准备](../docs/lab/teleop.md)并启动 HTS 后运行。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml
```

**策略先做离线预检。** `--check` 加载可信检查点并核对部署配置，跳过设备连接和推理。它与 `--print-config` 互斥。模型使用物体点云时，另加 `--task-dir tasks/lift_cube`。

```bash
POLICY=experiments/lift_cube/checkpoints/latest.pt
python scripts/run_policy.py "$POLICY" --config workcell.yaml --check
python scripts/run_policy_with_dagger.py "$POLICY" --config workcell.yaml --check
```

按[部署指南](../docs/lab/deploy.md)核对推理模式和设备后，选择其中一个入口，去掉 `--check` 即连接真机。会话目录中的 `run_config.yaml` 保存实际参数，`session_result.json` 保存逐轮结果。启用录制后，每轮 Raw 位于该目录下的 `episode_001/` 等子目录。

示教与策略会话中，`B` 开始，`S` 请求保存，`D` 放弃本轮，`Q` 退出。人工跟随时按空格请求保持，停稳后按 `V` 恢复。DAgger 中，策略运行时按 `V` 请求接管，人工跟随时按 `V` 请求交还。**`Esc` 只请求软件急停。**

## 使用手部与物体点云

先按[物体跟踪指南](../docs/data/objects.md)准备 `task.json`、网格或参考图及跟踪依赖。以下步骤离线运行，会写入任务目录或录制目录。

```bash
TASK=tasks/lift_cube
python scripts/hoi/prepare_task.py "$TASK"
python scripts/hoi/sample_template.py "$TASK" --config workcell.yaml
python scripts/hoi/annotate_episodes.py episodes/lift_cube "$TASK" --config workcell.yaml
```

1. [prepare_task.py](hoi/prepare_task.py) 为每个物体生成或更新 `mesh/mesh_tracking.obj`。
2. [sample_template.py](hoi/sample_template.py) 生成 `hoi/template.npz`，已有模板默认检查后复用。
3. [annotate_episodes.py](hoi/annotate_episodes.py) 将物体位姿和有效性写入每轮录制的 `hoi.h5`。

手部默认使用随包模板。需要重新采样时，先设置 `environment.hand_template_dir` 和 `hand_num_points`，再运行 [generate_hand_template.py](hoi/generate_hand_template.py)。导出与部署应使用同一份模板，重新采样可能改变点序。
