# 策略部署

常规评估用训练好的策略控制 xArm7 和 XHand。需要在同一轮内用 VR 接管并记录纠正示范时，使用 DAgger 入口。[DAgger 人工干预](dagger.md)

## 启动评估

在装有 `dexmani_policy` 的实验环境中，从仓库根目录运行。

```bash
python scripts/run_policy.py /path/to/checkpoints/latest.pt \
  --record-raw --output rollouts/my_task
```

- `--num-episodes` 和 `--max-duration` 分别控制轮数与每轮运行时限，默认 20 轮、每轮 60 秒。传入 `--max-duration none` 可取消时限。
- `--output` 保存会话配置 `run_config.yaml` 和结果 `session_result.json`。`--record-raw` 额外记录 RGB-D、关节与触觉等观测，并增加采集负载。做对照评估时应固定录制设置。[Raw 录制](data.md#raw-录制)
- 用 `--print-config` 离线检查声明配置。检查点和 `--config` 指定的 Python 文件均须来自可信来源。
- 依赖物体点云的策略用 `--task-dir` 指定离线标注时使用的任务资产。真机策略的场景视觉表示至多选一路，可选 `object_pointcloud` 或 `point_cloud`，两者均可与手部点云搭配。[物体重建与 HOI](object_reconstruction.md)

## 观测与动作

每轮按控制周期读取模型所需的观测，预测一段动作，再按执行模式提交目标。关节策略直接生成关节目标，末端策略通过逆运动学生成机械臂目标。两种模式的 XHand 目标都使用 SDK 顺序的 12 个关节角，单位为弧度。

准备期间若机械臂实测关节超出配置的操作限位及反馈舍入容差，本轮记为 `preparation_failed`。停稳后可调整起始姿态，重新开始一轮。录制期间若 Raw 相机来源失效，本轮结束，已发布文件的 `recording_truncated_reason` 记录原因。

| `execution.mode` | 动作交接 |
| --- | --- |
| `sync`（默认） | 当前动作段提交完毕后发起下一次预测。 |
| `async` | 提前请求下一段，按采样以来经过的控制步对齐动作。 |
| `rtc` | 提前请求下一段时提供剩余动作前缀，交接时按已提交的动作数对齐。 |

Async 和 RTC 可通过 `execution.prefetch_steps` 调整预取步数。XHand 反馈暂时中断、物体点云缺失或过期时，系统会暂停发送策略动作。恢复条件满足后，从新观测重新推理。评估失败或超时时，可从 `session_result.json` 查看本轮结束原因。

## 操作一轮

| 按键 | 操作 |
| --- | --- |
| **B** | 就绪后开始一轮。 |
| **S** 或 **C** | 保存并结束本轮。 |
| **D** | 结束本轮并丢弃录制。 |
| **Q** | 保存并退出会话。 |
| **Esc** | 急停退出。 |
| **H** / **T** | 待命时按 **H** 回位。五指无接触时按 **T** 校准触觉。 |

真机评估应启用 xArm 硬件保护，并保持物理急停可达。
