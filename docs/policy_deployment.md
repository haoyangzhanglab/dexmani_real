# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 从最近几拍观测预测一段动作，DexMani Real 负责选择当前要执行的一步、控制臂手并记录结果。需要在运行中用 VR 纠正时，使用 [DAgger](dagger.md)。

## 启动评估

先完成[真机准备](../README.md#标定与真机准备)。所有策略都需要 xArm7 和 XHand 反馈。根据检查点的[观测字段](data.md#字段与单位)和录制选项准备其他设备。

| 输入或录制需求 | 现场条件 |
| --- | --- |
| 关节、末端、指尖、`hand_pointcloud` | 由实测关节和机器人模型生成。只用这些字段且不录制时无需相机 |
| 触觉 | 采集通道和无接触校准条件与训练时一致 |
| `rgb`、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需外参 |
| `point_cloud` | RGB-D、外参和训练时的场景点云配置。去桌面时还需桌面标定 |
| `object_pointcloud` | RGB-D、外参和位姿跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

[预检](../dexmani_real/deploy/preflight.py)核对动作维度、控制周期和点云配置。在线输入不能同时包含场景和物体点云，`depth` 仅供离线使用。物体模板摘要、顺序或点数不匹配会阻止启动。正运动学模型的 URDF 摘要缺失或不一致会告警，正式对照前请核实。

**以下命令会连接真机。** `policy` 可以是可信检查点或含 `checkpoints/latest.pt` 的实验目录。只查看声明配置时使用 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

默认使用 `cuda:0`，最多 20 轮，每轮 60 秒。`--max-duration none` 取消时限。`--output` 保存配置和结果，加 `--record-raw` 才会录制[自主轨迹](data.md#raw-录制)。省略输出目录时，启用录制会写入 `rollouts/session_*`，否则只在终端报告。

## 操作一轮

1. 待命时检查场景和姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 等待观测就绪和首次预热。进入控制后开始计时。
3. 按 **S** 或 **C** 结束本轮并保存已启用的录制。按 **D** 丢弃本轮录制，保留评估结果。
4. 按 **Q** 保存退出，**Esc** 请求软件急停。

## 从观测到动作

```mermaid
flowchart LR
    Input["传感器观测"] --> History["观测历史"]
    History -->|按需推理| Prediction["预测动作序列"]
    Prediction --> Scheduler["调度器"]
    Scheduler -->|选取一步| Command["动作解码与提交"]
    Command -->|后续实测反馈| Input
```

1. [组帧](../dexmani_real/deploy/inputs.py)按检查点选择字段，用最近 `n_obs_steps` 拍构成观测历史。历史不足时重复首帧。模型同时使用 RGB 和场景或物体点云时，取生成点云的同一相机帧，保留原始来源时间。
2. [推理](../dexmani_real/deploy/model_interface.py)读取请求时的观测历史。[调度器](../dexmani_real/deploy/scheduler.py)决定何时请求、切换序列和选取动作。
3. [动作解码](../dexmani_real/deploy/actions.py)将 `action` 的 19 个关节角直接作为目标。`action_ee` 的前 9 维是末端位姿，经[逆运动学](../README.md#xarm7-末端跟随)转成臂关节角，再拼接后 12 维手部目标。
4. [控制循环](../dexmani_real/deploy/rollout.py)复核反馈、控制权和动作时限。只有完整提交才产生动作记录，实际运动由后续反馈反映。

## 执行模式

每次预测 `future_steps` 步，最多执行其中的 `action_steps` 步。控制周期 `control_dt_s` 和 `action_steps` 默认来自检查点。`prefetch_steps` 决定最多提前几步请求下一段。

| 模式 | 何时请求 | 如何衔接 |
| --- | --- | --- |
| `sync`（默认） | 用完当前序列后请求，不设置预取 | 等待预测完成，从新序列首步开始 |
| `async` | 必须指定预取步数 | 按发起预测后经过的控制拍数选择动作，跳过已过期的步 |
| `rtc` | 默认提前 1 步，需要模型支持 | 用旧序列剩余动作引导预测，按推理期间实际提交的策略步数衔接 |

例如，推理期间过了两拍，只有一拍实际提交了旧动作。`async` 按经过的两拍推进，`rtc` 按已提交的一步衔接。两种模式都要求 `future_steps ≥ 3`，预取步数范围为 1 到 `min(action_steps, future_steps - 2)`。

将下例保存为 `experiment.py`，启动时加 `--config experiment.py`。已有现场配置时只修改 `execution`。对照 RTC 引导效果时，固定模式与预取步数，将 `rtc_guidance_cap` 从默认的 10 改为 0。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

### 提交时限与动作连续性

- **预测时效**从最新一拍输入中最早的必需来源算起。`execution.max_prediction_age_s` 默认 0.25 秒，包含组帧、推理、预取等待和首步提交。每完整提交该序列的一步，后续时限才增加一个控制周期。
- **提交预算**需覆盖手部写入和确认，`hand.submission_budget_s` 默认 15 ms。预检与调度按相同的整数纳秒周期计算，预算必须小于控制周期和预测时限。实际可用时间还受旧目标有效期及反馈时效限制。
- **运动连续性**以新鲜实测作为首步和保持后的起点，连续动作以上次完整提交为参考。变化量按实际间隔限速，最多使用一拍额度。跳拍后不追发。

预测过期、交接超时或物体跟踪暂时丢失时，系统尝试保持并用新观测重新预测。旧目标已过期、设备反馈过期、动作越界、末端求解被拒或联合提交失败时，本轮结束。检查设备状态和失败原因后再启动下一轮。

## 评测口径

使用 `--output` 后，每次运行生成一个 `session_*` 目录。比较模型时固定任务、初始条件、控制周期、推理步数、录制开关和随机种子。`--seed` 默认 0，每轮重置一次。

| 文件 | 用来回答的问题 |
| --- | --- |
| `run_config.yaml` | 实际执行参数、采集通道和现场预处理是否与计划和训练条件一致 |
| `session_result.json` | 启动多少轮、为何结束、是否人工接管、出现哪些提交故障 |
| `episode_001_trace.json` 等 | 某个预测使用了哪些输入、选中了哪一步、何时提交 |
| `episode_*` | 启用录制后，对照[目标、实测轨迹和图像](data.md#检查与真机回放) |

**按 `started_utc` 非空统计实际启动轮次**，包括提前结束和丢弃录制的轮次。`duration_complete` 只表示达到时限。按任务标准单独标注成功，分开统计自主和人工辅助结果。

`duration_s` 包含轮内等待、暂停和接管。`policy_submission_hz` 是整轮平均策略提交频率。`inference_ms` 衡量模型组帧与推理耗时，`first_action_ms` 衡量输入来源到该预测首次完整提交的手部 SDK 回执间隔。两者均不能表示机器人实际到位时间。

### 追溯某一步

先在 `steps` 中找到执行拍，通过 `request_slot` 回查 `requests` 中的输入历史，再用 `control_ns` 对齐同轮 Raw 的 `timing/rows`。预测请求和实际提交可能相隔多拍。人工动作没有对应的模型请求。部分提交等故障单独记录在 `submission_failures`，不计入有效动作。
