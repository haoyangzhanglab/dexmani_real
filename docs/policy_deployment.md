# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 根据最近几拍观测预测一段动作，DexMani Real 决定每拍执行哪一步。要在运行中用 VR 纠正策略，使用 [DAgger 入口](dagger.md)。

## 启动评估

先完成[真机准备](../README.md#标定与真机准备)。部署需要 xArm7 和 XHand 反馈，其他设备取决于检查点的[观测字段](data.md#字段与单位)和录制选项。

| 需求 | 现场条件 |
| --- | --- |
| 关节、末端与指尖状态 | 由实测关节角得到。只用这些字段且不录制时无需相机 |
| 触觉 | 核对触觉通道和校准条件，保持与训练数据一致 |
| `hand_pointcloud` | 使用与训练一致的手部模型和模板，由实测关节角生成 |
| `rgb`、相机参数或 Raw 录制 | RealSense。输入 `camera_extrinsic` 还需要相机外参 |
| `point_cloud` | RGB-D、外参、裁剪、滤波和采样参数。默认去桌面需要桌面标定 |
| `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

[预检](../dexmani_real/deploy/preflight.py)在连接设备前核对动作维度、控制周期和点云配置。场景点云要求检查点包含米制单位和处理配置，物体点云要求模板摘要、物体顺序和点数匹配。两种点云不能同时作为在线输入。`depth` 仅支持离线导出。

**以下命令会连接真机。** `policy` 可以是可信检查点或含 `checkpoints/latest.pt` 的实验目录。只查看声明值时运行 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

默认使用 `cuda:0`，最多 20 轮，每轮 60 秒。`--max-duration none` 取消时限。加 `--record-raw` 保存[自主轨迹](data.md#raw-录制)。省略 `--output` 时，启用录制会写入 `rollouts/session_*`，否则只在终端报告。

## 操作一轮

1. 待命时检查场景和姿态。**H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 等待观测就绪。模型仅首次预热，每轮进入控制后开始计时。
3. **S** 或 **C** 结束本轮并保存已启用的录制。**D** 丢弃本轮录制，保留评估结果。
4. 按一次 **Q** 保存退出，**Esc** 请求软件急停。

## 从观测到动作

```mermaid
flowchart LR
    Tick["每拍采样"] --> History["观测历史"]
    History -->|按需| Model["模型推理"]
    Model -->|动作序列| Plan["动作调度"]
    Tick -->|推进控制拍| Plan
    Plan -->|选取一步| Act["解码与提交"]
    Act -->|后续实测反馈| Tick
```

- **组帧。** [PolicyInputs](../dexmani_real/deploy/inputs.py) 按检查点选取字段，用最近 `n_obs_steps` 拍构成观测历史。各来源保留自己的采样或接收时间。每轮开始、跳拍或进入保持时清空历史，历史不足时重复新段首帧。
- **预测与选择。** [模型线程](../dexmani_real/deploy/model_interface.py)使用发起预测时的历史。[调度器](../dexmani_real/deploy/scheduler.py)根据控制拍和剩余动作决定何时预取、切换或等待。切换控制权后，旧预测不能再驱动机器人。
- **解码与提交。** [解码器](../dexmani_real/deploy/actions.py)接受两种绝对目标。`action` 直接给出 19 个关节角。`action_ee` 的前 9 维给出末端位姿，经逆运动学求出臂关节角，再拼接后 12 维手部目标。[控制循环](../dexmani_real/deploy/rollout.py)在提交前复核反馈和动作时限。

**模型观测与录制行可能不同。** 两者共用本拍臂手实测值。模型同时使用场景点云和 RGB 时，两者来自同一相机帧，Raw 保存的 RGB-D 可能更新。物体点云也可能沿用较早的完整跟踪结果。分析时需对照来源时间。

## 执行模式

模型每次预测 `future_steps` 步，调度器最多执行其中的 `action_steps` 步。`prefetch_steps` 指旧序列还剩多少步时发起下一次预测。[执行配置](../dexmani_real/configs/deploy.py)中的控制周期 `control_dt_s` 和 `action_steps` 默认取自检查点。

| 模式 | 预取步数 | 新序列从哪里开始执行 |
| --- | --- | --- |
| `sync`（默认） | 不填 | 旧序列执行完再预测，从新序列首步开始。等待期间没有新策略目标 |
| `async` | 必填 | 按发起预测后经过的控制拍数选取动作。跨拍的动作会跳过 |
| `rtc` | 默认 1 | 以旧序列剩余动作为预测前缀，按预测期间实际完整提交的策略步数衔接 |

**跳拍示例。** 设 `action_steps=3`、`prefetch_steps=2`、`future_steps=10`。第 0 拍请求序列 A，第 2 拍预取序列 B，两次推理均在下一拍前返回。A1 表示序列 A 的第 1 步。

| 模式 | 第 1 拍 | 第 2 拍 | 第 3 拍 | 第 4 拍 | 第 5 拍 |
| --- | --- | --- | --- | --- | --- |
| `async` | A2 | A3 | 跳过 | B3 | B4 |
| `rtc` | A1 | A2 | 跳过 | A3 | B3 |

Async 从请求拍开始计时，第 1 拍时 A1 已过期。RTC 只在完整提交后推进，跳拍后仍要执行 A3。

将下例保存为 `experiment.py`，启动时加 `--config experiment.py`。已有现场配置时只修改 `execution`，保留其余设备和感知参数。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

Async 和 RTC 要求 `future_steps ≥ 3`，预取范围为 1 到 `min(action_steps, future_steps - 2)`。提前预测给推理留出时间，也可能增大观测到提交的延迟。RTC 需要模型支持。做引导消融时固定 `mode="rtc"` 和预取步数，只将 `rtc_guidance_cap` 从默认 `10.0` 改为 `0.0`。

错过异步交接、物体跟踪过期或手部等待新反馈时，程序尝试保持并用新观测重新预测。关节反馈过期、场景点云失效或预测超时会结束本轮。

## 评测口径

使用上面的 `--output` 后，每次运行生成 `rollouts/pick_apple/session_*`。在 `run_config.yaml` 中对照 `declared_execution` 和 `effective_parameters.execution` 确认实际执行参数。检查训练与现场预处理差异时，对照 `training_processing` 和 `effective_parameters.actual_processing`。

比较调度模式时固定任务、权重、推理步数和控制周期。`--seed` 默认 0，每轮重置一次，暂停和交还沿用轮内随机序列。

`session_result.json` 的 `episodes` 保存每次尝试。**`started_utc` 非空的试次计入轮数，包括提前结束和丢弃录制的试次。** `duration_complete` 只表示达到时限。成功与否按任务标准单独标注，自主和人工辅助试次分开统计。

| 每轮指标 | 含义 |
| --- | --- |
| `duration_s` | 从进入控制到控制循环首次判定本轮结束，含轮内等待、暂停和人工接管，排除启动预热和停机收尾 |
| `policy_submissions` | 策略[完整提交](data.md#raw-录制)次数。除以非零的 `duration_s` 得到整轮平均提交频率 |
| `inference_ms` | 模型线程开始组帧到预测成功返回，含后来丢弃的预测，排除预热。`count` 为返回次数 |
| `observation_to_submission_ms` | 该预测最后一帧模型观测读取完成到手部 SDK 回执，包含动作等待执行的时间 |
| `skipped_slots` / `handoff_misses` | 跳过的控制拍数 / 错过交接而进入保持的次数 |
| `submission_failures` | 提交故障及已发生的设备操作。例如臂目标已经发布，手部确认超时。这类请求不计入完整提交，也不生成动作标签 |

两种延迟均按每轮报告 `p50` 和 `p95`。执行同一预测序列的后几步时，观测到提交的延迟会增加。判断机器人何时到位，还需查看[实测轨迹](data.md#检查与真机回放)。
