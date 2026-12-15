# DAgger 人工纠正

策略先自主执行，操作者通过 VR 接管并示范纠正动作，再将控制权交还策略。一轮可以多次接管。**只有人工控制期间[完整提交](data.md#raw-录制)的目标及对应观测进入 Raw。** 自主执行和交接等待都不产生示范标签。

## 启动会话

按[策略部署](policy_deployment.md#启动评估)准备检查点与真机，完成 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。此入口自动录制 RGB-D，即使策略只使用关节状态也需要 RealSense。启动时保持右手可见，按提示完成骨长标定。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

使用物体点云时还需传入 `--task-dir`。人工控制沿用策略的控制周期。接管、交还和等待均计入[单轮时长](policy_deployment.md#评测口径)。

## 接管与交还

| 阶段 | 操作 | 机器人行为 |
| --- | --- | --- |
| 自主运行 | 按 **B** 开始 | 策略根据观测预测并执行动作 |
| 请求接管 | 按 **V**，保持右手可见、手形稳定 | 停用旧预测，等待臂手停稳并建立映射 |
| 人工纠正 | 看到“人工控制已接管”后再动作 | 跟随腕姿和手形的相对变化，开始记录示范 |
| 交还策略 | 再按 **V** | 结束示范段，停稳后用新观测预测，保持至首条新策略动作提交 |

[接管模块](../dexmani_real/experiments/dagger.py)记录接管时的 XHand 实测关节角和人手的[重定向](hand_retargeting.md#从人手运动到臂手目标)结果。之后将人手相对这一刻的关节角变化量叠加到 XHand 的起始关节角上。操作者开始时无需模仿机械手的手形。

策略因物体跟踪中断而暂停时，无法发起新的接管。人工控制期间若腕姿跳变、VR 断连、手部反馈短暂中断或新目标被拒绝，程序会尝试保持并重新建立映射。等接管提示重新出现后再继续。恢复后的示范另起一段，旧动作不会重发为纠正样本。

按 **S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部纠正，**Q** 保存并退出，**Esc** 请求急停。

## 导出纠正数据

一轮最多保存一份 Raw。没有完整提交的人工动作时，该轮只有评估记录。在 `session_result.json` 中，`takeover_requests` 统计已接受的请求，`expert_entries` 统计实际进入人工控制的次数，`expert_submissions` 统计人工完整提交数。核对可训练数据时，以已保存录制的 `raw.segment_lengths` 为准。

每个连续段独立生成训练窗口。以 DP3 的 16 帧窗口、前补 1 帧和后补 7 帧为例，连续 12 帧能生成 5 个窗口，分成两个 6 帧的片段则没有可用窗口。保留中断边界，避免跨段拼接。

将 `session` 换成实际会话目录，按[原示教的 DP3 配置](data.md#导出训练数据)单独导出本轮纠正。

```bash
session=rollouts/pick_apple/session_YYYYMMDD_HHMMSS
python scripts/export_zarr.py "$session" --preset dp3 \
  --output datasets/pick_apple_dagger.zarr
```

### 汇总多轮纠正

采集结束后需要显式合并数据并重新训练。先核对任务名、控制周期、观测字段与动作表示。使用 `object_pointcloud` 时先对纠正录制做[物体标注](object_reconstruction.md#标注与导出)。

以原示教为基础，用 `--session NAME DIR` 追加各轮纠正。将下例的目录和排除项换成实际值。无需排除时去掉 `--exclude`。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --session r1 rollouts/pick_apple/session_20261210_100000 \
  --session r2 rollouts/pick_apple/session_20261211_100000 \
  --exclude r1/episode_003 \
  --output datasets/pick_apple_r2.zarr
```

原示教保留原 ID。会话中同名录制分别记为 `r1/episode_001` 和 `r2/episode_001`。会话名应唯一，跨轮保持不变。每个目录只读取直接下级的录制。

对比多轮结果时，建议从基线开始就固定验证来源。默认训练不留出验证集。如需留出，用原示教的实际 ID 替换下例占位符，并在基线和各轮训练中传入相同的 `dataset.val_source_episodes`。已有留出集时，可从基线 `config.yaml` 的 `training_data.val_source_episodes` 复制 ID。

```bash
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_r2.zarr" action_key=action \
  'dataset.val_source_episodes=[episode_YYYYMMDD_HHMMSS]'
```

显式指定验证来源时，保持 `dataset.val_episodes=0`（默认值）。同一份 Raw 的所有连续段一起留出。该配置只划分数据，训练入口不会自动计算验证指标。
