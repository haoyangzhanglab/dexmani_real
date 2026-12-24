# 把一个检查点带回工位

[返回首页](../README.md) · [环境与配置](environment.md) · [工位标定](workcell.md) · [收集纠正数据](export.md)

先确定本轮要测自主表现，还是允许人工纠正。两种入口共享模型加载、观测处理和臂手控制。评估时请分开记录自主完成与人工介入的轮次。

| 入口 | VR 接管 | 每轮 Raw |
| --- | --- | --- |
| `run_policy.py` | 无 | 默认关闭，用 `--record-raw` 开启 |
| `run_policy_with_dagger.py` | 有 | 默认开启，记录策略和人工两种控制来源 |

## 1. 先做离线预检

在装有匹配版本 `dexmani_policy` 的环境中，指定可信的模型文件或训练目录。下面用 CPU 举例。实际部署前还要用计划中的设备、配置和推理参数预检一次。

```bash
POLICY=checkpoints/move_block.pt
python scripts/run_policy.py "$POLICY" --config workcell.yaml --device cpu --num-episodes 1 --check
python scripts/run_policy_with_dagger.py "$POLICY" --config workcell.yaml --device cpu --num-episodes 1 --check
```

`--check` 会加载检查点，但跳过推理和设备连接。`--print-config` 只解析配置，跳过模型加载。查看预检输出的实际权重、任务、动作模式、频率、观测历史、预测长度、执行步数和输入字段。

| 出现差异的位置 | 先检查什么 |
| --- | --- |
| `joint` 或 `eef` | 前者用 `action` 19 维，后者用 `action_ee` 21 维并在线求 IK。两者都要求启用 XHand，训练时的动作语义必须匹配 |
| 视觉输入 | 检查相机分辨率、序列号、外参和点云预处理。可用 `--camera-calibration` 指定标定文件。若序列号未指定，实际相机对应关系留到连接时核对 |
| 模态与标定 | `depth` 可离线导出，在线策略不直接接收此字段。需要触觉时核对本轮校准条件与训练记录 |
| `object_pointcloud` | 两个入口都要加 `--task-dir`，检查[物体模板和跟踪资源](objects.md) |
| DAgger | 另加载 VR 朝向和手部重定向，可传 `--vr-transform`。接管使用策略频率 |

`--no-record-rgbd` 仅关闭 Raw 中的相机记录。模型需要的相机仍会启动，缺少相机记录会限制后续重新导出。

## 2. 明确每次预测怎样执行

默认从检查点读取周期和动作步数。部署周期必须与训练一致。`--action-steps` 覆盖每个动作块计划执行的步数，`--inference-steps` 改变模型推理步数。比较调度方式时固定权重、输入和采样设置。

| `execution.mode` | 何时请求下一块 | 延迟时如何处理 |
| --- | --- | --- |
| `sync`，默认 | 当前块结束后请求，不配置预取 | 成功提交才推进动作，等待仍受本拍及预测期限约束 |
| `async` | 剩余步数达到预取条件时请求 | 按控制拍索引，跳过计算期间已经过去的动作 |
| `rtc` | 将现有动作前缀交给支持 RTC 的模型 | 交接时扣除已经完整提交的前缀，拒解不消耗动作 |

要试异步模式，将下面一段合并到同一份 `workcell.yaml`，再运行预检。

```yaml
execution:
  mode: async
  prefetch_steps: 1
```

开启预取要求 `future_steps >= 3`。预取步数范围为 1 到 `min(n_action_steps, future_steps - 2)`。`async` 要显式给出，`rtc` 缺省采用 [RTC 配置](../dexmani_real/configs/presets/rtc.yaml)中的 1 步和 `rtc_guidance_cap=10.0`。预取首段最早在下一拍执行。

默认 `max_prediction_age_s=0.25`，首步预算从观测来源时间算起，还要给手部写入留时间。默认 `policy_stall_timeout_s=1.0`。若反复等待，先分清输入过期、推理超时 `prediction_timeout` 和策略长时间没有进展 `policy_no_progress`，再调整采样或推理耗时。

## 3. 运行一轮

**以下命令会连接真机。** 先检查[工位、急停和负载](workcell.md)。确认相机视野、物体初始位置、夹持状态及实际使用的手部模板。策略和接管期间 XHand 过流只告警。下例选用 `cuda:0`，两个入口按实验目的任选一个。

```bash
python scripts/run_policy.py "$POLICY" --config workcell.yaml \
  --device cuda:0 --num-episodes 1 --record-raw --output rollouts
```

```bash
python scripts/run_policy_with_dagger.py "$POLICY" --config workcell.yaml \
  --device cuda:0 --num-episodes 1 --output rollouts
```

待命时 `H` 回位，`T` 在五指无接触时校准触觉。按 `B` 开始。`S` 或 `C` 保存结束，`D` 放弃本轮录制，`Q` 保存并退出，`Esc` 请求软件急停。默认配置为 20 轮、每轮 60 秒、种子 0，示例命令限制为一轮，时长沿用工位 YAML。策略入口可用 `--max-duration none` 取消时长上限。已进入控制阶段的轮次即使丢弃也占用轮数。

### DAgger 中途接管

1. 策略运行时按 `V`。程序进入 `TAKEOVER_PENDING`，中断当前策略动作，等待停稳和新的稳定手形。看到 `EXPERT` 或人工接管提示后再移动。
2. 需要换手位时按空格，进入 `EXPERT_PAUSED`。摆好手后按 `V` 重新建锚。此时仍由人工接管。
3. 在 `EXPERT` 状态按 `V` 请求交还。`RETURN_PENDING` 期间保持，停稳后基于新观测预测，首个新目标提交后才恢复策略。旧预测不会接着执行。
4. 如果终端提示策略已停用，可用 `S` 保存已收集的纠正。先查看本轮的错误和停滞记录，再安排下一次实验。

## 4. 复核结果

`--output` 指定父目录，默认 `rollouts/`。每次运行新建 `session_YYYYMMDD_HHMMSS/`。`run_config.yaml` 用于复核实际参数，`session_result.json` 保存会话与逐轮结果，已发布的 Raw 位于 `episode_001/` 等目录。

- 对照 `termination_reason`、`errors`、`prediction_stall`、`submission_failures` 和 `raw`。正常退出只说明会话结束，任务是否完成要由实验判据决定。
- `policy_submissions` 和 `expert_submissions` 统计提交次数。`assisted` 还考虑人工部分提交，`null` 表示无法确定，不能计作无人介入。
- 即使关闭 Raw，也要检查 `overcurrent_count` 和 `hand_hold`。有 Raw 时用[录制摘要](recordings.md)核对回执和分段，再按 `--supervision human` 导出纠正。

[模型预检](../dexmani_real/policies/preflight.py) · [在线观测](../dexmani_real/policies/inputs.py) · [动作调度](../dexmani_real/policies/action_chunking.py) · [策略执行](../dexmani_real/experiments/rollout/policy.py) · [结果字段](../dexmani_real/experiments/rollout/results.py)
