# 实验脚本速查

在**仓库根目录**运行命令。示例任务为 `lift_cube`。用 `--help` 查看脚本选项。

先离线预览[默认配置](../dexmani_real/configs/presets/)，核对设备和工作区。后续示例中的 `workcell.yaml` 是本机配置文件，只需填写有变化的参数。沿用默认配置时可省略 `--config workcell.yaml`。

```bash
python scripts/collect_teleop.py lift_cube --print-config
```

## 设备与标定

**键盘点动和相机外参标定会驱动机械臂。** 操作前核对负载、活动空间和硬件急停。末端工作区限制无法覆盖所有连杆和手指的碰撞风险。

按需运行下表脚本，例如 `python scripts/tools/check_xhand.py --config workcell.yaml`。标定结果保存在 `environment.calibration_dir`。

| 脚本 | 操作 |
| --- | --- |
| [tools/check_xhand.py](tools/check_xhand.py) | 只读取关节角和指尖触觉，不发送动作。 |
| [tools/view_realsense.py](tools/view_realsense.py) | 预览 RGB-D。`P` 开关点云，`S` 切换原始与处理后的点云。 |
| [keyboard_jog.py](keyboard_jog.py) | 用 `WASD`、方向键和 `IJKL` 点动，`R` 回位。 |
| [calibrate_vr_heading.py](calibrate_vr_heading.py) | 启动手部追踪（HTS），面朝机器人 +X 方向。使用 `--ref wrist` 时伸直右臂指向 +X。 |
| [calibrate_camera.py](calibrate_camera.py) | 将标记固定在末端，变换姿态后按空格采样，按 `Enter` 求解并保存合格的外参。 |
| [calibrate_table_plane.py](calibrate_table_plane.py) | 完成相机外参标定后清空桌面，按 `Enter` 采集深度，确认后保存。 |

## 采集示教

**以下命令连接真机。** 先完成 VR 朝向标定并启动 HTS。每轮录制需设定时长上限，`run.max_duration_s` 默认为 60 秒。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml
```

默认将状态和 RGB-D 保存到 `episodes/lift_cube/episode_<时间戳>/`。只录状态用 `--record state`。**`--record none` 只关闭录制，仍会控制真机。**

### 示教与策略运行按键

| 按键 | 操作 |
| --- | --- |
| `B` | 开始一轮 |
| `S` 或 `C` | 结束本轮并保存录制 |
| `D` | 丢弃本轮 |
| `H` | 待命时回位 |
| `T` | 待命时校准触觉，保持五指无接触 |
| 空格 | 暂停人工跟随。普通 VR 示教中途暂停会导致整轮无法导出 |
| `V` | 暂停后恢复跟随。在 DAgger 中按一次接管，再按一次交还策略 |
| `Q` | 退出会话 |
| `Esc` | 请求软件急停 |

**XHand 过流时**，示教、策略执行和 DAgger 单轮运行期间只告警并记录。待命、回位、触觉校准和真机回放时会请求停止并锁存故障，需检查设备并重启会话。

## 查看与回放

将 `EP` 换成实际的单轮 Raw 目录。先查看摘要，再从列出的候选段中选择一段。以下两条命令均为离线操作。

```bash
EP=episodes/lift_cube/episode_20260115_103000_000001
python scripts/visualize_episode.py "$EP" --info
python scripts/replay_episode.py "$EP" --config workcell.yaml --segment 0
```

- 录制包含 RGB-D 和 XHand 数据时，去掉 `--info` 可用 Rerun 预览。
- 段号和行号从 0 开始。用 `--rows 12 28` 替换 `--segment 0`，可选取同一候选段内的第 12 至 27 行。
- **加 `--execute` 会直接启动真机回放。** 请先核对轨迹和起始姿态。回放会排除受过流影响的动作。

## 导出训练集

输入可以是一轮 Raw 或包含多轮录制的目录。`--output` 必须指向新目录。下面的示例导出动作前的实测关节角 `joint_state` 和已确认的关节目标 `action`。

```bash
python scripts/export_zarr.py episodes/lift_cube --config workcell.yaml \
  --fields joint_state action --output datasets/lift_cube_joints.zarr
```

需要视觉观测时，用 `--preset <名称>` 替换 `--fields joint_state action`。所有预设都包含上述两个字段。

| 预设 | 额外观测 |
| --- | --- |
| `dp` | RGB 图像 |
| `dp3`（默认） | 场景点云 |
| `flowmatch` | 场景点云、RGB 图像、相机内外参 |
| `cordvip` | 手部点云和[物体点云](#物体点云标注) |

导出场景点云需要录制时的 RGB-D 和相机外参。启用去桌面时，该轮还需保存桌面标定。

### 选择训练数据

- 导出动作时默认选取人工示教和 DAgger 接管片段。没有人工接管的 DAgger 轮次会跳过。
- 导出纯策略录制的动作时加 `--supervision policy`。只导出观测时，默认保留所有通过验收的动作拍。
- 用 `--include` 指定必须导出的录制，用 `--holdout` 排除已有 Zarr 中的录制，避免训练集与留出集重叠。

### 查看验收结果

示例报告为 `datasets/lift_cube_joints.export_report.json`。即使只导出关节，也会检查该轮录制的全部数据流。异常结束、丢拍、回执缺失或对齐失败会拒绝整轮，报告中列出原因。**单独出现 XHand 过流告警不影响导出。**

## 策略部署与接管

将 `POLICY` 指向可信的检查点或训练目录。使用物体点云时加 `--task-dir tasks/lift_cube`。以下命令分别预检普通策略和 DAgger，均不连接设备或执行推理。

```bash
POLICY=../dexmani_policy/experiments/lift_cube/checkpoints/latest.pt
python scripts/run_policy.py "$POLICY" --config workcell.yaml --check
python scripts/run_policy_with_dagger.py "$POLICY" --config workcell.yaml --check
```

选择一个入口，**去掉 `--check` 即连接真机**。DAgger 需要 VR 朝向标定和 HTS。

普通策略默认不录制 Raw，DAgger 默认录制 RGB-D。两者均可指定 `--record state` 或 `--record rgbd`。录制保存在 `rollouts/session_<时间戳>/episode_001/` 等子目录。操作见[运行按键](#示教与策略运行按键)。

## 物体点云标注

为 `cordvip` 离线补充物体轨迹时，录制需包含 RGB-D 和相机外参。安装物体跟踪依赖，在任务目录准备 `task.json`，为每个物体提供米制网格，或参考图和尺度信息。

```bash
TASK=tasks/lift_cube
python scripts/hoi/prepare_task.py "$TASK"
python scripts/hoi/sample_template.py "$TASK" --config workcell.yaml
python scripts/hoi/annotate_episodes.py episodes/lift_cube "$TASK" --config workcell.yaml
```

物体模板保存到任务目录的 `hoi/template.npz`，轨迹写入每轮录制的 `hoi.h5`。导出和部署应使用同一份模板。手部默认使用随包模板，如需[重新采样](hoi/generate_hand_template.py)，先设置 `environment.hand_template_dir`。
