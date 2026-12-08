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

仅请求关节或触觉且关闭 Raw 录制时，会话跳过相机初始化。场景点云 `point_cloud` 与对应的 RGB 共用来源帧序号和时间。Worker 发布首个处理结果即就绪；策略运行时遇到空点云会以 `pointcloud_invalid` 结束本轮。预测窗口须为形状 `(future_steps, control_action_dim)` 的有限实数数组，校验通过后才交给调度器。

按 **S** 或 **C** 结束本轮，按 **Q** 保存并退出，按 **Esc** 急停退出。

跳过控制槽后，下一次有效观测会填满模型历史窗口。启用 Raw 录制时，从下一次完整提交的臂手目标开始新段。

| `execution.mode` | 动作交接 | 未指定 `prefetch_steps` 时 |
| --- | --- | --- |
| `sync` | 当前窗口最后一个动作完整提交后，再发起预测。 | 忽略预取参数 |
| `async` | 在交接槽接纳新预测，按距请求观测已过去的槽数取动作。错过交接就保持臂手。 | `min(action_steps, future_steps // 2)` |
| `rtc` | 预取时传入剩余动作前缀，交接时按实际已提交的动作数对齐。 | 1 步 |

在 `--config` 指定的 Python 文件里显式设置 `execution.prefetch_steps` 会覆盖 Async 或 RTC 默认值。取值须满足 `1 <= prefetch_steps <= action_steps` 且小于 `future_steps`。`--print-config` 显示声明值，加载检查点后才会解析默认值。

Async 观测或动作映射跨过控制槽时，跳过该槽动作，在当前槽重新采样和选取动作。若执行窗口也已耗尽，系统尝试在交接槽接续，否则保持臂手、清空观测历史和 IK 参考，进入 `RESUMING`。旧推理沿用原始 deadline。按时完成的旧结果会丢弃，超时则将 `prediction_expired` 写入 `termination_details` 并结束本轮。确认保持后，策略用新观测重置模型上下文，首条新动作完整提交后恢复运行。

每轮结果的 `inference_ms.count` 是预测任务的耗时样本数，包括正常返回和异常退出的调用，不包括预热。`p50`、`p95`、`p99` 和 `max` 以毫秒统计 `PolicyWorker._predict` 的执行时间，从构建观测开始，包含必要的 `reset_episode`，直到预测结果通过动作窗口校验或任务抛出异常。GPU kernel 没有单独计时，设备动作提交和执行在计时范围之外。

可将 p95、p99 与 `prefetch_steps × control_dt_s` 换算成同一单位比较，再结合 `skipped_slots` 和结束原因判断错过交接的原因。指定 `--output` 后，有效配置写入 `run_config.yaml`，各轮结果写入 `session_result.json`。

## HOI 观测恢复

依赖物体点云的策略需要与离线标注一致的任务资产。点云缺失或过期时，系统进入 `HOI_HOLD`，机械臂减速并保持，XHand 在反馈允许时保持实测指位。观测恢复后，策略用新观测重新预测，首条新命令完整提交后继续运行。[物体重建与 HOI](object_reconstruction.md)
