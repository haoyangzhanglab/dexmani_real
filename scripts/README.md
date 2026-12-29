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

按空格可暂停跟随，保持稳定后按 **V** 恢复。纯 VR 示教一旦使用空格离合，训练导出就会拒绝整轮。保存提示只确认 Raw 已写入，训练数据的验收结果见导出报告。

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

输入为单轮目录或直接包含多轮录制的目录，输出须为新目录。默认只写入合格轮次。使用 `--include` 时，指定的每轮都必须通过，否则只生成验收报告。

| 所需特征 | 导出选项 |
| --- | --- |
| 场景点云 | `--preset dp3`（默认） |
| RGB 图像 | `--preset dp` |
| 场景点云、RGB 和相机内外参 | `--preset flowmatch` |
| 手部和物体点云 | `--preset cordvip`，先[准备模板与物体位姿](../third_party/cordvip_geometry/README.md) |
| 仅关节状态和动作 | `--fields joint_state action`，适用于 `state` 录制 |
| 关节、触觉和动作 | `--fields joint_state finger_tactile_force taxel_tactile_force action`，可只选一种触觉 |

各预设均包含关节状态和动作，需要录制 XHand 数据。即使只导出观测（如 `--fields joint_state`），也按 `--supervision` 选择控制拍。

- `human`（默认）选取人工示教和 DAgger 的专家动作。DAgger 无专家动作时跳过，多段接管时整轮拒绝。
- `policy` 只选取自主执行录制（`policy_rollout`），不提取 DAgger 中的策略动作。

**每轮 Raw 最多导出一个连续训练段。** 漏拍、预算不足跳拍、异常结束、部分提交、回执缺失或选中样本无效都会导致整轮拒绝。允许启动等待、正常接管交接和停止前尚未提交的末拍。

在 `<输出名>.export_report.json` 的 `rejected_episodes` 中查看拒绝原因 `reason` 和出错的 Raw 拍号 `tick`（若可定位）。Zarr 的 `source_row_ranges` 记录每轮入选的原始拍号范围。

`--holdout` 按 `episode_id` 排除留出集，要求留出集的每个 Raw 来源恰好对应一个 Zarr episode。

## 部署与接管

将 `POLICY` 设为可信的模型文件或训练目录。先用 `--check` 加载模型并预检，此时不连接设备、不执行推理。使用物体点云的策略还需指定 `--task-dir`。

```bash
python scripts/run_policy.py "$POLICY" --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

确认工位就绪后，选一条命令去掉 `--check` 运行，按 **B** 开始。自主执行默认不录制，可加 `--record rgbd`。DAgger 默认录制 RGB-D，按 **V** 接管，再按 **V** 交还策略。录制保存在 `rollouts/session_*/`。

> 示教、策略执行和 DAgger 单轮运行期间，XHand 过流仅告警并记录。真机回放时，过流会触发停止请求并锁存故障。

## 查看结果与提交故障

- 已发布的录制在 `episode.json` 中查看结束原因和 `submission_failures`。
- 策略和 DAgger 的 `session_result.json` 用 `episodes[].episode` 指向已发布的报告。未发布或未录制时直接查 `episodes[].submission_failures`。
- 录制未发布且有提交故障时，查看录制根目录下 `episode_*.submission-failures.json` 的 `events`。有会话报告时可按 `episodes[].raw.submission_failure_path` 定位。

有 Raw 时，按 `command_id` 对照 `data.h5` 的 `control/commands`。故障事件中，`arm_published_ns` 仅表示臂目标已发布到邮箱，`hand_write` 记录手部 SDK 写入，`hand_confirmed_ns` 记录主进程确认时间。`arm_publication_unknown` 或 `hand_submission_unknown` 为真时，对应结果仍未确认。是否到位以实测反馈为准。

`hand_hold` 是最近一次手部保持的摘要，可能为 `null`。停机可复用已有保持。
