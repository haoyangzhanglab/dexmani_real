# 策略部署

常规评估由策略控制 xArm7 与 XHand。需要在运行中用 VR 接管并记录纠正示范时，使用 [DAgger 人工干预采集](dagger.md)。两种模式都要求启用 XHand。

## 启动评估

从仓库根目录运行。以下示例将会话结果和 Raw 录制写入 `rollouts/my_task` 下的会话目录。

```bash
python scripts/run_policy.py /path/to/checkpoints/latest.pt \
  --record-raw --output rollouts/my_task
```

- 默认只在终端显示结果。仅指定 `--output` 时保存会话配置和评估结果，加上 `--record-raw` 才录制 Raw。
- 就绪后按 **B** 开始一轮。默认评估 20 轮，每轮从进入运行状态起计时 60 秒。用 `--num-episodes` 调整轮数，用 `--max-duration` 调整时限或传入 `none` 取消时限。
- 可用 `--print-config` 离线查看配置。检查点和 `--config` 指定的 Python 文件都须来自可信来源，自定义配置在打印时也会执行。

## 运行与停止

策略根据实测观测预测动作。关节策略直接给出关节目标，末端策略用逆运动学求机械臂关节目标。两者的 XHand 目标都按 SDK 顺序使用 12 个关节角，单位为弧度。XHand 目标越界超过舍入容差，或末端旋转无效时，本轮结束，原因见会话结果中的 `termination_details`。

按 **S** 或 **C** 结束本轮，按 **Q** 保存并退出，按 **Esc** 急停退出。

跳过控制槽后，下一次有效观测会填满模型历史窗口。启用 Raw 录制时，从下一次完整提交的臂手目标开始新段。

| `execution.mode` | 动作交接 | 未指定 `prefetch_steps` 时 |
| --- | --- | --- |
| `sync` | 当前窗口最后一个动作完整提交后，再发起预测。 | 忽略预取参数 |
| `async` | 在交接槽接纳新预测，按距请求观测已过去的槽数取动作。错过交接就保持臂手。 | `min(action_steps, future_steps - 1)` |
| `rtc` | 预取时传入剩余动作前缀，交接时按实际已提交的动作数对齐。 | 1 步 |

Async 窗口耗尽时，系统清空旧计划、观测历史和 IK 参考，进入 `RESUMING`。若旧推理仍在运行，系统保持臂手并等到该请求原有的 deadline。按时完成的旧结果会丢弃，超时则以 `prediction_expired` 结束本轮。确认保持后，策略用新观测重置模型上下文，首条新动作完整提交后恢复运行。

每轮结果的 `inference_ms` 记录已完成预测的次数及 p50、p95、p99、最大耗时，覆盖观测转换、必要的上下文重置和模型推理。预热单独执行。可将 p95、p99 与 `prefetch_steps × control_dt_s` 换算成同一单位比较，再结合 `skipped_slots` 和结束原因判断错过交接的原因。指定 `--output` 后，有效配置写入 `run_config.yaml`，各轮结果写入 `session_result.json`。

## HOI 观测恢复

依赖物体点云的策略需要与离线标注一致的任务资产。点云缺失或过期时，系统进入 `HOI_HOLD`，机械臂减速并保持，XHand 在反馈允许时保持实测指位。观测恢复后，策略用新观测重新预测，首条新命令完整提交后继续运行。[物体重建与 HOI](object_reconstruction.md)
