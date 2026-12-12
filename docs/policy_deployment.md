# 策略部署

常规评估用训练好的策略控制 xArm7 和 XHand。需要在同一轮内用 VR 接管并记录纠正示范时，使用 DAgger 入口。[DAgger 人工干预](dagger.md)

## 启动评估

在装有 `dexmani_policy` 的实验环境中，从仓库根目录运行。

```bash
python scripts/run_policy.py /path/to/checkpoints/latest.pt \
  --record-raw --output rollouts/my_task
```

- `--num-episodes` 和 `--max-duration` 默认限制为 20 轮、每轮 60 秒。传入 `--max-duration none` 可取消时限。
- `--output DIR` 在 `DIR/session_*` 下保存会话配置 `run_config.yaml` 和结果 `session_result.json`。加 `--record-raw` 后还会录制 RGB-D、关节和触觉。只指定 `--record-raw` 时默认写入 `./rollouts/session_*`。两项都省略时只输出到终端。
- 用 `--print-config` 离线检查声明配置。检查点和 `--config` 指定的 Python 文件均须来自可信来源。
- 依赖物体点云的策略用 `--task-dir` 指定离线标注时使用的任务资产。真机策略的场景视觉表示至多选一路，可选 `object_pointcloud` 或 `point_cloud`，两者均可与手部点云搭配。[物体重建与 HOI](object_reconstruction.md)

## 观测与动作

每轮按控制周期读取模型所需的观测。历史不足时重复首帧，跳过控制周期后从当前帧重新积累。关节策略直接生成关节目标，末端策略通过逆运动学生成机械臂目标。两种模式的 XHand 目标都使用 SDK 顺序的 12 个关节角，单位为弧度。

准备期间若机械臂实测关节超出配置的操作限位及反馈舍入容差，本轮记为 `preparation_failed`。停稳后可调整起始姿态，重新开始一轮。

| `execution.mode` | 动作交接 |
| --- | --- |
| `sync`（默认） | 当前动作段提交完毕后发起下一次预测。 |
| `async` | 提前请求下一段，按采样以来经过的控制步对齐动作。 |
| `rtc` | 提前请求下一段时提供剩余动作前缀，交接时按已提交的动作数对齐。 |

Async 和 RTC 可通过 `execution.prefetch_steps` 调整预取步数。物体点云缺失或过期，或 XHand 读取出现 CRC 错误、仍在等待新反馈时，系统暂停策略动作并请求保持，恢复后从新观测重新推理。关节反馈过期、场景点云失效或预测超出截止时间会结束本轮。录制期间 Raw 相机来源失效也会结束本轮，并在 `recording_truncated_reason` 中记录原因。

## 评测口径

- `session_result.json` 中的 `episodes` 保留每次尝试。按 `started_utc` 非空统计实际轮数。准备失败或取消不占轮数，进入控制后即使尚未提交动作、按 **D** 丢弃录制或提前终止，也占一轮。
- 每轮从获准控制开始计时。准备、预热和录制收尾不计时，等待首个预测、暂停保持和人工干预都计时。`duration_complete` 只表示用完时限。试次结束原因记录在 `episodes[].termination_reason` 和 `termination_details` 中，任务成功需按实验标准另行判定。
- 对照实验应固定录制设置和执行模式。开启 Raw 会增加负载。每个连续段从首次完整提交起记录。段内若某一拍没有新提交，仍保留观测，动作字段记为 NaN。检查录制时同时查看 `raw.status`、`raw.path` 和 `raw.error`，已发布目录也可能有收尾异常。[Raw 录制](data.md#raw-录制)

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
