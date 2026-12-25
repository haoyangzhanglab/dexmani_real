# 实验脚本速查

按需安装[项目依赖](../pyproject.toml)，在**仓库根目录**运行命令。示例任务名为 `lift_cube`。`workcell.yaml` 是本机配置文件，只需填写与[配置预设](../dexmani_real/configs/presets/)不同的参数。

所有脚本都支持 `--help`。除 [prepare_task.py](hoi/prepare_task.py) 外，均支持 `--config` 和 `--print-config`。预览配置时仍需提供必填参数，不连接设备。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml --print-config
```

## 设备检查与标定

**点动和相机外参标定会控制机械臂。** 操作前核对工位配置、负载和硬件急停。运行格式为 `python scripts/<脚本路径> --config workcell.yaml`。标定结果保存在 `environment.calibration_dir`。

| 脚本 | 用途与操作 |
| --- | --- |
| [tools/check_xhand.py](tools/check_xhand.py) | 读取关节角和各触觉通道的有效指尖数，随后断开，不下发动作。 |
| [tools/view_realsense.py](tools/view_realsense.py) | 预览 RGB-D。`P` 开关点云，`S` 切换原始与处理后的点云。 |
| [keyboard_jog.py](keyboard_jog.py) | 用 `WASD`、方向键和 `IJKL` 点动，`R` 回位。启用 XHand 时，手先于臂回位。 |
| [calibrate_camera.py](calibrate_camera.py) | 将标记固定在末端，点动到不同姿态。空格采样，`Enter` 求解，合格后更新 `cameras.json`。 |
| [calibrate_table_plane.py](calibrate_table_plane.py) | 先标定相机外参，再清空桌面。`Enter` 采集深度，确认后写入 `table_plane.json`。 |
| [calibrate_vr_heading.py](calibrate_vr_heading.py) | 面朝机器人 +X 方向，用头显标定。加 `--ref wrist` 时伸直右臂指向 +X。结果写入 `vr_transform.json`。 |

## 采集示教与部署策略

**VR 示教会连接真机。** 先完成 VR 朝向标定并启动手部追踪（HTS）。录制示教时，`run.max_duration_s` 需设为有限时长。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml
```

**策略预检**只加载模型并检查配置，不连接设备或执行推理。将 `POLICY` 指向可信的检查点或训练目录。使用物体点云时加 `--task-dir tasks/lift_cube`。

```bash
POLICY=../dexmani_policy/experiments/lift_cube/checkpoints/latest.pt
python scripts/run_policy.py "$POLICY" --config workcell.yaml --check
python scripts/run_policy_with_dagger.py "$POLICY" --config workcell.yaml --check
```

预检通过后，选择一个入口，**去掉 `--check` 即连接真机**。DAgger 接管也需要 VR 标定和 HTS。

| 入口 | `--record` 可选值（粗体为默认值） | 默认输出目录 |
| --- | --- | --- |
| [VR 示教](collect_teleop.py) | **`rgbd`**、`state`、`none` | `episodes/<任务名>/episode_<时间戳>/` |
| [策略执行](run_policy.py) | **`none`**、`state`、`rgbd` | `rollouts/session_<时间戳>/` |
| [DAgger 接管](run_policy_with_dagger.py) | **`rgbd`**、`state` | `rollouts/session_<时间戳>/` |

- `--output` 指定输出根目录。`rgbd` 录制状态和图像，`state` 不保存图像。**`none` 仅关闭 Raw 录制，仍会控制真机。**
- `B` 开始，`S` 或 `C` 结束并请求保存，`D` 丢弃本轮，`Q` 退出。`Esc` 请求软件急停。
- 人工控制时按空格暂停，停稳后按 `V` 恢复。DAgger 中，策略运行时按 `V` 接管，人工控制时按 `V` 交还。

策略会话的 `run_config.yaml` 记录实际配置，`session_result.json` 汇总各轮结果。录制保存在 `episode_001/` 等子目录。排查提交失败时查看 `submission_failures`，若有文件引用，按 `command_id` 在对应的 `episode.json` 中查找详情。

## 查看与回放

将 `EP` 换成含 `data.h5` 和 `episode.json` 的单轮 Raw 目录。以下两条命令均为离线操作。

```bash
EP=episodes/lift_cube/episode_20260115_103000_000001
python scripts/visualize_episode.py "$EP" --info
python scripts/replay_episode.py "$EP" --config workcell.yaml --segment 0
```

- [录制摘要](visualize_episode.py)列出结束原因、回放检查失败原因和候选段。含 RGB-D 和 XHand 数据时，去掉 `--info` 可用 Rerun 预览。
- [回放预检](replay_episode.py)的段号和行号均从 0 开始。可将 `--segment 0` 换成 `--rows 12 28`，选取同一候选段内的行区间 `[12, 28)`。

**加 `--execute` 会直接启动真机回放。** 请先核对轨迹和起始姿态。

## 导出训练集

[export_zarr.py](export_zarr.py) 接受单轮 Raw 目录或含多轮录制的目录。`--output` 必须指向尚不存在的目录。以下示例只导出关节状态和动作。

```bash
python scripts/export_zarr.py episodes/lift_cube --config workcell.yaml \
  --fields joint_state action --output datasets/lift_cube_joints.zarr
```

`joint_state` 是动作前的实测关节角，`action` 是通过设备回执检查的关节目标。默认使用人工示教，DAgger 录制只取专家接管片段。导出纯策略录制的动作时加 `--supervision policy`。

也可用 `--preset <名称>` 代替 `--fields`。预设默认选用 `dp3`，均包含 `joint_state` 和 `action`。

| 预设 | 额外观测 |
| --- | --- |
| `dp` | RGB 图像 |
| `dp3` | 场景点云 |
| `flowmatch` | 场景点云、RGB 图像、相机内外参 |
| `cordvip` | 手部点云和物体点云 |

导出场景点云需要录制时的 RGB-D 和相机外参。启用去桌面时，还需要该轮录制保存的桌面标定。

## 离线标注物体点云

为 `cordvip` 补充物体轨迹时，录制需包含 RGB-D 和相机外参。安装物体跟踪依赖，在任务目录准备 `task.json`。每个物体可提供米制网格，也可提供参考图和尺度信息。

```bash
TASK=tasks/lift_cube
python scripts/hoi/prepare_task.py "$TASK"
python scripts/hoi/sample_template.py "$TASK" --config workcell.yaml
python scripts/hoi/annotate_episodes.py episodes/lift_cube "$TASK" --config workcell.yaml
```

[物体模板](hoi/sample_template.py)保存在任务目录的 `hoi/template.npz`，[轨迹标注](hoi/annotate_episodes.py)写入每轮录制的 `hoi.h5`。手部默认使用随包模板。需要[重新采样](hoi/generate_hand_template.py)时，先设置 `environment.hand_template_dir`。导出与部署应使用同一份模板。
