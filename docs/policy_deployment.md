# 策略部署与评估

一次[评估会话](../dexmani_real/deploy/evaluate.py)加载一个检查点，可连续运行多轮。DexMani Policy 根据观测历史预测一段动作，DexMani Real 负责按控制周期选择动作、提交目标和记录结果。若要在策略执行中人工纠正，请使用 [DAgger 入口](dagger.md)。

## 启动评估

先完成[真机准备](../README.md#标定与真机准备)。所有策略都需要 xArm7 和 XHand 的实测反馈。只使用关节状态、末端位姿或指尖位置且不录制时，无需相机。其他要求由[观测字段](data.md#字段与单位)决定。

| 输入或录制需求 | 现场条件 |
| --- | --- |
| 触觉 | 对应的 XHand 触觉通道，偏置校准条件与训练一致 |
| `rgb`、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需要当前相机的外参 |
| `point_cloud` | RGB-D、外参和与训练一致的裁剪、去桌面及采样配置。去桌面需要桌面标定 |
| `hand_pointcloud` | 训练时的手部模板和正运动学模型。模板摘要缺失或不一致时预检会提示 |
| `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

场景点云与物体点云不能同时输入，二者均可搭配手部点云。`depth` 可离线导出，当前部署不支持直接输入深度图。[部署预检](../dexmani_real/deploy/preflight.py)在连接设备前核对动作维度、执行周期和点云配置。使用场景点云时，检查点需保存点云处理配置和米制单位。物体点云需匹配模板摘要、物体顺序和点数。

**以下命令会连接真机。** 将 `policy` 换成可信检查点或含 `checkpoints/latest.pt` 的实验目录。只查看声明的配置时，运行 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

示例使用默认的 `cuda:0`，最多运行 20 轮，每轮限时 60 秒。`--max-duration none` 取消时限。加 `--record-raw` 可保存[原始录制](data.md#raw-录制)。

## 操作一轮

1. 待命时检查场景和初始姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 开始。程序等待观测就绪，首次运行时预热模型，随后进入控制。
3. 按 **S** 或 **C** 结束本轮并保存已启用的录制。**D** 丢弃本轮录制，仍保留评估结果。
4. 按一次 **Q** 保存并退出会话，**Esc** 请求急停。

## 从观测到动作

1. [观测组装](../dexmani_real/deploy/inputs.py)按检查点选取字段。每轮从新历史开始，历史不足时用首帧补齐。
2. [模型接口](../dexmani_real/deploy/model_interface.py)调用策略预测未来动作。[调度器](../dexmani_real/deploy/scheduler.py)决定本拍执行哪一步、何时发起下次预测。
3. [动作解码](../dexmani_real/deploy/actions.py)把策略动作转换为臂手关节目标。[控制循环](../dexmani_real/deploy/rollout.py)检查反馈时效并提交，实际运动以设备反馈为准。

| 训练标签 | 部署模式 | 一步动作 |
| --- | --- | --- |
| `action` | `joint` | 19 维，直接给出 7 个臂关节和 12 个手关节的绝对目标角 |
| `action_ee` | `eef` | 21 维，前 9 维为[末端位姿](data.md#字段与单位)，经逆运动学得到臂目标。后 12 维为手关节目标角 |

控制期间，物体跟踪结果缺失或过期、XHand 等待新反馈时，程序尝试保持臂手，恢复后重新预测。关节反馈过期、场景点云失效或预测超时会结束本轮。

**核对在线观测时注意帧来源。** 同时使用场景点云与 RGB 时，模型的两项输入来自同一帧，Raw 录制的 RGB-D 可能更新。物体点云也可能来自较早的有效跟踪帧。从 Raw 重建的观测与模型当时的输入可能存在时间差。

## 执行模式

[ExecutionConfig](../dexmani_real/configs/deploy.py) 的 `control_dt_s` 和 `action_steps` 默认取自检查点，分别决定控制周期和每段预测最多执行的步数。例如，在 16 Hz 下连续执行 8 步需 0.5 秒，等待预测会降低实际提交频率。

| `mode` | `prefetch_steps` | 相邻预测如何衔接 |
| --- | --- | --- |
| `sync`（默认） | 不填 | 当前动作段执行完再预测，等待期间没有新的策略目标 |
| `async` | 必须显式指定 | 提前预测，按发起预测后经过的控制周期选择新序列中的动作 |
| `rtc` | 默认 1 | 提前预测时把旧序列的剩余动作作为前缀，按实际完整提交的策略步数衔接 |

`prefetch_steps` 表示旧序列还剩多少步时开始下一次预测。`async` 和 `rtc` 要求至少 3 个未来步，预取范围为 1 到 `min(action_steps, future_steps - 2)`。预取越早，留给推理的时间越长，动作依据的观测也可能越旧。调节时一起看[交接失败次数和观测至提交延迟](#评测口径)。

将下面的配置保存为 `experiment.py`，启动时加 `--config experiment.py`。已有现场配置时只修改 `execution`，保留设备和感知参数。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

`rtc` 需要检查点支持。比较 RTC 引导的作用时，固定 `mode="rtc"` 和预取步数，只将 `rtc_guidance_cap` 从默认的 `10.0` 改为 `0.0`。

## 评测口径

上例将结果保存在 `rollouts/pick_apple/session_*`。只指定 `--record-raw` 时默认写入 `rollouts/session_*`。未指定输出目录且未启用录制时只在终端报告。

**核对实验条件。** 比较策略时固定测试任务、动作表示、控制周期和执行模式，注明观测与预处理差异。

- 在 `run_config.yaml` 中对照 `declared_execution` 和 `effective_parameters.execution`，查看加载检查点后实际生效的参数。训练与部署的预处理分别见 `training_processing` 和 `effective_parameters.actual_processing`。
- `--seed` 设定每轮相同的初始采样种子，默认 `0`。轮内暂停、跟踪恢复和人工交还都不会重置随机序列。比较推理设置时，还应核对权重选择和推理步数，可用 `--weights`、`--inference-steps` 指定。

**统计试次。** `session_result.json` 的 `episodes` 中，`started_utc` 非空的试次计入轮数，包括提前结束和丢弃录制的试次。`duration_complete` 仅表示达到时限。按任务标准单独标注成功与否，自主试次和人工辅助试次分开统计。

| 每轮指标 | 含义 |
| --- | --- |
| `duration_s` | 从进入控制开始计时，包含等待、暂停和人工接管 |
| `policy_submissions` | 策略目标的[完整提交](data.md#raw-录制)次数。除以非零的 `duration_s` 得到本轮平均提交频率 |
| `inference_ms` | 从组装历史观测到预测成功返回，含后来被丢弃的预测，不含预热。`count` 是成功返回的次数 |
| `observation_to_submission_ms` | 从该预测最后一帧观测的主机采集时刻到手部 SDK 回执，含等待执行的时间。只统计完整提交的策略动作 |
| `skipped_slots` / `handoff_misses` | 控制循环跳过的拍数 / 异步或 RTC 错过交接而进入保持的次数 |
| `submission_failures` | 提交故障及已发生的臂目标发布和手部写入情况 |

两种延迟均报告 `p50` 和 `p95`，无样本时为 `null`。判断机器人何时实际到达目标，还需检查[实测轨迹](data.md#检查与真机回放)。
