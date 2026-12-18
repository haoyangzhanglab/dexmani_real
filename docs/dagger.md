# DAgger 人工纠正

策略先自主执行。操作者用 VR 接管需要纠正的片段，完成后交还策略。一轮内可多次接管。**Raw 只保存人工跟随阶段的数据**，包括完整提交的动作和短暂等包时的观测。整轮自主与人工执行情况都保留在评估结果中。

## 启动会话

完成[策略部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。[DAgger 入口](../scripts/run_policy_with_dagger.py)自动录制，即使策略只用关节状态也需要 RealSense。物体点云策略还要用 `--task-dir` 指定[任务资产](object_reconstruction.md#在线部署)。

**以下命令连接真机。** 请替换为可信检查点。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

**V 的含义取决于当前控制状态。** 人工跟随时按 V 会交还策略。只想换个手腕位置时，先按空格离合。

| 当前状态 | 操作 | 接下来会发生什么 |
| --- | --- | --- |
| 待命 | 按 **B** | 策略开始自主运行 |
| 自主运行 | 按 **V**，右手保持可见且稳定 | 停止使用旧预测，保持臂手，等待设备停稳和 VR 对齐 |
| 等待接管 | 看到“人工控制已接管”后再动作 | 按策略的控制频率录制人工纠正。等待中再按 **V** 会取消请求，进入交还流程 |
| 人工跟随，需要换位 | 按**空格**，等停稳再移手 | 暂停跟随和录制，控制权仍留在人工侧 |
| 离合或跟踪暂停 | 检查现场和 VR，保持手形稳定后按 **V** | 重新对齐，恢复后另起一段 |
| 人工跟随，纠正完成 | 按 **V** | 结束人工片段，停稳后用新观测预测，保持至第一条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)用当下的人手姿态与机器人实测抓握建立[相对映射](hand_retargeting.md#xhand-手形映射)。首拍保持抓握，随后跟随手形和开度变化。接手时无需模仿机器人的指位。

- 手部反馈短暂中断、手形无效或普通拒解时，系统先保持。只有原连接的 VR 跟踪连续有效，才可自动重新对齐。腕姿跳变、跟踪过期或重连后，按提示用 **V** 重新接管。
- 物体点云策略在开始本轮前需要有效跟踪。轮内暂时丢失物体时可以接管，交还前需等跟踪恢复。若模型已报错，不能交还，按 **S** 结束本轮。
- **S** 或 **C** 保存结束，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。暂停与交接均计入单轮时长。

## 核对纠正数据

在 `session_result.json` 中查看每轮的 `takeover_requests`（请求次数）、`expert_entries`（进入人工控制次数）、`expert_submissions`（人工提交步数）和 `policy_returns`（成功交还次数）。一次请求可能被取消，暂停恢复也可能产生新的人工片段。论文中应说明干预次数的统计口径，并分开报告自主完成与人工辅助完成。

没有完整人工提交的轮次不会产生示范目录。对已保存的轮次，按 `raw.path` [检查录制](data.md#检查与真机回放)，确认纠正方向和连续段长度。保留同目录的 `session_result.json`，导出时需要它核实轮次结果。

## 汇总多轮纠正

保持任务名、控制周期和字段与基础示教一致。若使用物体点云，先为新增录制做[物体标注](object_reconstruction.md#标注与导出)。把下面的路径替换为直接包含 `episode_*` 的会话目录。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_r2.zarr
```

基础示教保留原来源 ID。命名会话用 `r1/episode_001` 和 `r2/episode_001` 区分同名录制。下一轮继续使用相同的批次名。排除某份录制可加 `--exclude r1/episode_003`。

### 跨轮固定验证集

按[基线训练示例](data.md#共用数据集训练-dp3-和-flowmatch)将 `zarr_path` 改为新数据集，保持 `dataset.val_source_episodes` 中的来源 ID 不变。追加数据后，仅固定随机种子可能改变留出的示教。最后用相同的[开环对照窗口](data.md#读取开环对照窗口)和[真机评测条件](policy_deployment.md#评测口径)比较各轮模型。
