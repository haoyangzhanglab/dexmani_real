[DexMani Real](../README.md) / 05

# 运行策略与采集人工纠正

假设抓取策略能接近方块，却常在闭合前偏向一侧。先判断偏差来自输入、调度还是模型输出。只有在问题确实需要新的示范时，再用 DAgger 接管并保存修正过程。

## 从检查点开始

模型训练在 `dexmani_policy` 中完成。当前环境需要能导入 `dexmani_policy.deployment`。`POLICY` 可以是检查点文件或含 `checkpoints/latest.pt` 的目录。**加载检查点可能执行代码，只使用可信来源，即使仅运行预检。**

```bash
export POLICY=/path/to/pick/checkpoints/latest.pt
python scripts/run_policy.py --num-episodes 1 --print-config
python scripts/run_policy.py "$POLICY" --num-episodes 1 --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

`--print-config` 不加载模型。`--check` 走与真机相同的[模型预检](../dexmani_real/policies/preflight.py)，但不连接设备、不执行预测、不创建运行目录。使用 CPU 预检时显式传 `--device cpu`，并确认所选模型支持该设备。需要物体点云时还要传 [`--task-dir`](hoi.md)。

逐项核对预检输出中的任务名、权重、动作模式、控制频率、历史帧数、预测步数、执行步数和输入字段。重点看三个容易被忽略的条件。

- 训练周期必须与部署一致。`execution.control_dt_s` 留空时沿用检查点，不能用它任意改变播放速度。接管期间也使用策略周期。
- `action` 输出绝对关节目标，`action_ee` 输出基座系末端位姿和手部目标角。后者需要在线 IK。两者均要求启用 XHand。
- 同名字段还要匹配预处理、标定图像尺寸、点数和模板等条件。`depth` 可离线导出，当前没有同名的在线策略输入。未指定相机序列号时，实际外参条目要等连接后核实。

### 先比较同一段数据

下面以接收关节状态和场景云、输出关节目标的 DP3 检查点为例。沿用上文的 `POLICY`，把 `EPISODE` 换成一轮包含 RGB-D、相机外参和所需桌面标定的示教。导出时使用与训练相同的预处理配置。

```bash
export EPISODE=episodes/pick/episode_0001
export SOURCE_ID="$(basename "$EPISODE")"
export DATASET=datasets/pick_dp3.zarr
python scripts/export_zarr.py "$EPISODE" --preset dp3 --output "$DATASET"
```

已有训练集时可直接指定 `DATASET` 和根属性 `source_episodes` 中的 `SOURCE_ID`。在同一终端启动 Python，取出该来源的第一个评估窗口。示例只组装输入与监督，不启动策略会话。

```python
import os

from dexmani_policy.deployment import load_policy
from dexmani_real.policies.evaluation import iter_action_windows

policy = load_policy(os.environ["POLICY"], device="cpu")
windows = iter_action_windows(os.environ["DATASET"], policy, source_id=os.environ["SOURCE_ID"])
window = next(windows)
print(window.segment, window.source_row, window.targets.shape)
print({name: value.shape for name, value in window.observation.items()})
```

`source_row` 对应窗口最后一帧观测和首个监督动作。段尾可能只有部分未来标签。若时间或输入定义不一致，先回到[训练集的来源与对齐](training_data.md)检查，避免把窗口错位解释成动作偏差。

## 选择预测与执行的节奏

[策略输入](../dexmani_real/policies/inputs.py)在段首重复第一帧补足历史。[动作调度器](../dexmani_real/policies/action_chunking.py)管理当前动作块和待交接的预测。`future_steps` 是模型预测跨度，`--action-steps` 是每块最多执行的步数，`--inference-steps` 调整模型内部推理步数。

| `execution.mode` | 何时计算下一块 | 交接时从哪里取动作 |
| --- | --- | --- |
| `sync` | 当前块用完再请求，等待期间仍检查停止和接管 | 按完整提交推进，时间不足时缩短可执行窗口 |
| `async` | 在旧块末尾预取 | 按请求以来经过的控制拍数选择下标，过时的动作不会补发 |
| `rtc` | 预取时给模型提供旧窗口尚未执行的动作前缀 | 扣除已经完整提交的前缀步数，跳拍只消耗时间预算 |

默认使用同步模式。若要比较异步预取，把以下字段放入自己的实验 YAML，保存为 `async.yaml`。

```yaml
execution:
  mode: async
  prefetch_steps: 1
```

```bash
python scripts/run_policy.py "$POLICY" --config async.yaml --check
python scripts/run_policy.py "$POLICY" --config dexmani_real/configs/presets/rtc.yaml --check
```

预取要求 `future_steps ≥ 3`，提前量在 1 到 `min(n_action_steps, future_steps - 2)` 之间。同步模式不接受提前量。RTC 还要求检查点支持前缀引导。可在 RTC 模式将 `rtc_guidance_cap` 设为 0，保留相同调度条件比较引导效果。

首步期限从最新一行观测中最早参与计龄的来源开始计算，使用 `max_prediction_age_s`。模型排队、特征计算和设备提交都占用时间。每完整提交一步，后续步的期限才前进一拍，整块仍受预测跨度限制。推理返回得晚不会重新获得完整窗口。

## 真机运行与接管

**以下两条命令都会连接设备，按目标选一条。** 先完成现场检查和对应的 `--check`。普通策略默认只写配置和结果，示例用 `--record-raw` 保留控制记录。DAgger 默认录制整轮，还需要 VR 与朝向标定。

```bash
python scripts/run_policy.py "$POLICY" --num-episodes 1 --record-raw --output rollouts/pick
python scripts/run_policy_with_dagger.py "$POLICY" --num-episodes 1 --output rollouts/pick_dagger
```

预检使用了自定义配置、设备或标定时，实际运行也要传入相同参数。`--no-record-rgbd` 只影响归档，视觉策略仍会打开需要的相机。后续要从纠正数据导出视觉字段时应保留图像。

待命时 `B` 开始，`H` 回位，`T` 校准无接触的手部触觉。`S` 或 `C` 结束并请求保存，`D` 请求丢弃，`Q` 保存退出，`Esc` 请求软件急停。已开始控制的轮次即使丢弃也占用轮数，暂停计入本轮时长。

### DAgger 中的 V 键

[控制权交接](../dexmani_real/experiments/rollout/dagger.py)取决于当前阶段。以闭合前纠正一次偏移为例。

1. **策略运行中按 `V`。** 系统清空旧观测历史和调度状态，放弃旧预测，进入 `TAKEOVER_PENDING`。等待停稳并保持手形稳定，直到终端确认人工控制已接管。等待接管时再次按 `V` 会请求交还。
2. **在 `EXPERT` 阶段修正。** 用腕部相对位移调整位置，再改变手形。需要移动操作者手位时按空格，进入 `EXPERT_PAUSED`。这时按 `V` 是恢复人工控制。
3. **在 `EXPERT` 阶段按 `V` 交还。** 系统先保持并检查停稳，再从新观测预测。第一条新动作完整提交后才恢复自主运行。若提示策略已停用，保留人工纠正并按 `S` 结束。

## 读结果，决定哪些数据进入下一轮

会话在 `--output` 下新建 `session_*` 目录。`run_config.yaml` 保存模型、调度和实际采集参数。`session_result.json` 保存会话及各轮结果。录制成功的 `episode_*` 目录与它们同级。

- `policy_submissions` 和 `expert_submissions` 统计完整提交次数。`assisted` 表示是否发生人工辅助。人工臂目标已发布也会计为辅助，若无法判定则可能为 `null`。评估任务成功率还需要单独的任务判据。
- 若出现 `prediction_stall`，用 `reason` 区分推理超时 `prediction_timeout` 与长时间没有自主提交进展 `policy_no_progress`。接管前已经启动的推理仍可能超时。
- 在 Raw 的 `control/commands` 中，`request_slot` 标识产生预测请求的控制拍，`action_index` 标识实际选中的动作。对照 `request`、关节目标与设备回执检查偏差。未选中的整段预测不写入 Raw。

将新会话加入已有示教时，为它取一个稳定的名称。下例的 `correction_1/episode_001` 是导出来源名，目录应替换为实际发布的会话目录。

```bash
export SESSION=rollouts/pick_dagger/session_YYYYMMDD_HHMMSS
python scripts/export_zarr.py episodes/pick --session correction_1 "$SESSION" \
  --supervision human --fields joint_state action --output datasets/pick_corrected.zarr
```

这里用关节字段核对来源。正式再训练应选择模型所需的完整字段。`source_metadata` 中的 `expert_ratio` 用合格的专家新动作行数除以整轮控制拍数，在观测对齐前计算。某个专家片段仍可能因图像缺失而缩短，以最终 `source_row_ranges` 为准。

下一步 · [准备模板与跟踪物体](hoi.md)
