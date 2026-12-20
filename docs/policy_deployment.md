# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 根据最近几拍观测预测一段动作，DexMani Real 逐拍选择目标、控制臂手并记录结果。需要用 VR 纠正时，使用 [DAgger](dagger.md)。

## 从观测到动作

1. **组装观测**　[观测模块](../dexmani_real/deploy/inputs.py)收集最近 `n_obs_steps` 拍，历史不足时重复首帧。点云使用最新完成的结果，配套 RGB 取自同一来源帧。
2. **预测与调度**　[模型接口](../dexmani_real/deploy/model_interface.py)返回 `future_steps` 步动作。[调度器](../dexmani_real/deploy/scheduler.py)决定何时请求新序列、何时切换和当前选哪一步。
3. **解码目标**　[动作解码](../dexmani_real/deploy/actions.py)将 `action` 直接解释为 19 个关节角。对 `action_ee`，先把前 9 维末端位姿经[逆运动学](../README.md#xarm7-末端跟随)转换为 7 个臂关节角，再拼接 12 个手部目标角。
4. **提交与反馈**　[控制循环](../dexmani_real/deploy/rollout.py)复核控制权、反馈和时限。完整提交才计入执行步数，后续实测进入下一拍观测。

## 启动评估

### 离线预检

`policy` 可以是可信检查点或含 `checkpoints/latest.pt` 的实验目录。`--check` 加载模型并[核对部署配置](../dexmani_real/deploy/preflight.py)，不连接设备，也不运行推理。要比较预测与示教目标，使用[开环评估](data.md#读取开环对照窗口)。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy.py "$policy" --check --device cpu
```

核对任务、[观测字段与动作表示](data.md#字段与单位)、控制频率和执行步数。所有策略都需要 xArm7 和 XHand 的实测反馈。其余准备取决于输入和录制需求。

| 需求 | 现场准备 |
| --- | --- |
| 仅关节、末端、指尖或手部点云 | 由关节反馈和机器人模型生成，无 RGB-D 录制时可不接相机 |
| 触觉 | 核对通道、采样时效和无接触校准条件 |
| RGB、相机参数或 RGB-D 录制 | RealSense。使用外参时核对相机序列号，带内参的 RGB 应与训练分辨率一致 |
| 场景点云 | RGB-D 和外参。检查点需保留导出时的米制点云配置，去桌面还需桌面标定 |
| 物体点云 | RGB-D、外参和跟踪后端。预检和运行都用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

在线策略可选择场景点云或物体点云，两者都可搭配手部点云。原始 `depth` 不能直接作为在线输入。预检会提示视觉和触觉处理参数的差异，运行时采用现场配置。自动选择相机时，连接后还需核对序列号和外参。

### 连接真机

**完成[现场检查](../README.md#标定与真机准备)后再运行。** 沿用预检时的实验配置和标定参数。默认使用 `cuda:0`，最多 20 轮，每轮 60 秒。

```bash
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

1. 待命时检查场景和姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B**，等待观测就绪和首次模型预热。进入控制后开始计时，轮内等待、暂停和接管均计入时长。
3. **S** 或 **C** 结束并保存本轮。**D** 丢弃本轮录制和逐步轨迹，保留评估摘要。**Q** 保存退出，**Esc** 请求软件急停。

普通评估默认只保存配置和结果。加 `--record-raw` 录制自主轨迹，每段从首次完整提交开始。`--no-record-rgbd` 仅关闭 Raw 图像录制，模型需要的视觉输入保持不变。

## 执行模式

控制周期和每段执行步数默认沿用检查点。`--action-steps` 限制一段预测最多执行多少步，优先于 `execution.action_steps`。`--inference-steps` 调整模型内部的采样步数，控制周期不变。

| 模式 | 何时预测 | 新序列从哪一步开始 |
| --- | --- | --- |
| `sync`（默认） | 当前段执行完再请求 | 从首步开始 |
| `async` | 显式设置 `prefetch_steps`，提前请求 | 跳过请求后已经过去的控制拍 |
| `rtc` | 用剩余动作引导预测，默认提前一步，需模型支持 | 跳过请求后实际提交的旧序列前缀 |

例如第 0 拍发起首次请求且预测立即完成，`sync` 可在本拍执行第 0 步。`async` 和 `rtc` 最早在第 1 拍执行，此时前者取第 1 步，后者因尚未提交旧动作而取第 0 步。

异步实验可将下例保存为 `experiment.py`，预检和执行都加 `--config experiment.py`。两种预取模式的预取步数范围均为 1 到 `min(action_steps, future_steps - 2)`。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

### 时限与中断

[预测时限](../dexmani_real/configs/deploy.py)从最新一拍中最早的必需动态输入算到首步提交确认。`execution.max_prediction_age_s` 默认 0.25 秒，包含组帧、推理和等待。每完整提交一步，后续时限才增加一个控制周期。

- 本拍时间不足时跳拍，不追发。预测过期或错过交接时，系统尝试保持，清空旧预测和历史，用新观测重新预测。
- 物体跟踪或必需触觉暂时缺失时，系统尝试保持并等待恢复。必需触觉连续缺失 1 秒会结束本轮。
- 目标或关节反馈过期、动作越界、逆解被拒、联合提交失败会结束本轮。臂已发布而手部未确认时记录部分提交。过流或保持失败按[异常恢复流程](hand_retargeting.md#过流与通信异常)处理。

## 评测口径

在输出目录的 `session_*` 下，用 `run_config.yaml` 核对实验条件，用 `session_result.json` 统计每轮结果。比较模型时固定初始条件、控制周期、推理步数、录制选项和随机种子。

| 指标 | 统计方式 |
| --- | --- |
| 实际启动轮次 | `started_utc` 非空，包括提前结束和丢弃录制的轮次 |
| 任务成功 | 按预先约定的任务标准标注 `success`。`duration_complete` 仅表示达到时限 |
| 人工辅助 | 人工臂目标一经发布，`assisted=true`，包括随后手部提交失败的情况。`null` 需复核后再分组 |
| 人工提交次数 | `expert_submissions` 只计完整提交的人工动作，不能用来统计接管次数 |

### 追溯某一步

加 `--trace` 后，在 `episode_001_trace.json` 中用 `steps[].request_slot` 找到对应预测，用提交拍的 `control_ns` 对齐 [Raw](data.md#raw-录制)。异步首个请求可能早于 Raw 首行，人工接管步没有对应的策略预测。
