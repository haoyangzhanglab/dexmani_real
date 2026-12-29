# 真机实验指南

在仓库根目录运行以下命令。先核对[设备参数](../dexmani_real/configs/presets/devices.yaml)和[实验配置](../dexmani_real/configs/presets/defaults.yaml)。用 `--config` 指定自定义配置，`--print-config` 可在连接设备前查看生效值。

> 真机操作前请清空机械臂活动空间，确认硬件急停可用。[键盘点动](keyboard_jog.py)和相机外参标定都会驱动机械臂。关闭录制仍会控制真机。

## 采集前

- 用 [XHand 检查工具](tools/check_xhand.py)查看关节和触觉反馈，用[相机预览](tools/view_realsense.py)检查视野。
- VR 示教和人工接管前，先[标定 VR 朝向](calibrate_vr_heading.py)。
- 使用场景或物体点云时，采集前先[标定相机外参](calibrate_camera.py)。场景点云默认去除桌面，还需[标定桌面平面](calibrate_table_plane.py)。导出时使用录制中保存的标定。

## 录制示教

```bash
python scripts/collect_teleop.py pnp_apple_banana
```

默认录制 RGB-D，单轮数据保存在 `episodes/pnp_apple_banana/episode_<时间戳>/`。`--record state` 不保存图像，`--record none` 关闭录制。

按 **B** 开始，**S** 或 **C** 停止并保存，**D** 丢弃本轮，**Q** 退出，**Esc** 触发软件急停。

按空格可暂停跟随，保持稳定后按 **V** 恢复。纯 VR 示教一旦使用空格离合，整轮数据就无法用于训练。

## 查看与回放

将 `EPISODE` 设为单轮目录。先查看候选片段，再预检选中的片段，编号从 0 开始。

```bash
python scripts/visualize_episode.py "$EPISODE" --info
python scripts/replay_episode.py "$EPISODE" --segment 0
```

去掉 `--info` 可用 Rerun 查看带 RGB-D 和 XHand 反馈的录制。轨迹回放需要 XHand。若只回放片段中的部分动作，将 `--segment 0` 换成 `--rows START STOP`，包含起点、不含终点。

**回放默认只做离线预检。** 加上 `--execute` 后会连接真机，起始姿态检查通过后直接回放，无需按 **B**。

## 导出训练集

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --output datasets/pnp_apple_banana.zarr
```

输入为单轮目录或直接包含多轮录制的目录，输出须为新目录。验收报告与输出目录同级，文件名为 `<输出名>.export_report.json`。

| 所需特征 | 导出选项 |
| --- | --- |
| 场景点云 | `--preset dp3`（默认） |
| RGB 图像 | `--preset dp` |
| 场景点云、RGB 和相机内外参 | `--preset flowmatch` |
| 手部和物体点云 | `--preset cordvip`，先[准备模板与物体位姿](../third_party/cordvip_geometry/README.md) |
| 仅关节状态和动作 | `--fields joint_state action`，适用于 `state` 录制 |

各预设均包含关节状态和动作，需要录制 XHand 数据。默认选取人工示教和 DAgger 的专家接管片段。导出自主执行的动作时加 `--supervision policy`。

## 部署与接管

将 `POLICY` 设为可信的模型文件或训练目录。先用 `--check` 加载模型并预检，此时不连接设备、不执行推理。使用物体点云的策略还需指定 `--task-dir`。

```bash
python scripts/run_policy.py "$POLICY" --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

确认工位就绪后，选一条命令去掉 `--check` 运行，按 **B** 开始。自主执行默认不录制，可加 `--record rgbd`。DAgger 默认录制 RGB-D，按 **V** 接管，再按 **V** 交还策略。录制保存在 `rollouts/session_*/`。

> 示教、策略执行和 DAgger 单轮运行期间，XHand 过流仅告警并记录。真机回放时，过流会触发停止请求并锁存故障。
