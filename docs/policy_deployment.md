# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 根据最近几拍观测预测一段动作，DexMani Real 逐拍选取目标、控制臂手并记录结果。需要用 VR 纠正时，使用 [DAgger 入口](dagger.md)。

## 从观测到动作

```mermaid
flowchart LR
    Sensors["传感器与关节反馈"] --> Obs["观测历史"]
    Obs --> Model["策略推理"]
    Model -->|动作序列| Schedule["逐拍调度"]
    Schedule --> Decode["动作解码"]
    Decode --> Robot["臂手联合提交"]
    Robot -->|后续实测| Sensors
```

1. [观测模块](../dexmani_real/deploy/inputs.py)取最近 `n_obs_steps` 拍，历史不足时重复首帧。点云使用最新完成的结果。若模型还用 RGB，配图跟随点云的来源帧，避免把旧点云与新图像拼在一起。
2. [模型线程](../dexmani_real/deploy/model_interface.py)用请求时的历史预测 `future_steps` 步动作。[调度器](../dexmani_real/deploy/scheduler.py)决定何时请求下一段、何时切换和当前选哪一步。
3. [动作解码](../dexmani_real/deploy/actions.py)将两种动作统一为关节目标。`action` 直接给出 19 个关节角。`action_ee` 的前 9 维末端位姿经[逆运动学](../README.md#xarm7-末端跟随)转换为 7 个臂关节角，再拼接 12 个手部目标角。
4. [控制循环](../dexmani_real/deploy/rollout.py)在提交前复核控制权、反馈和时限，完整提交后才计入执行步数。后续实测反馈用于判断运动结果。

## 启动评估

### 准备输入

所有策略都需要 xArm7 和 XHand 的实测反馈。按检查点的[观测字段](data.md#字段与单位)准备其他设备和资产。

| 输入或录制需求 | 现场条件 |
| --- | --- |
| 关节、末端、指尖、手部点云 | 由关节反馈和机器人模型生成。仅用这些字段且不录制时无需相机 |
| 触觉 | 核对触觉通道、时限和无接触校准条件 |
| RGB、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需外参 |
| 场景点云 `point_cloud` | RGB-D、外参和训练时的点云处理配置。去桌面时还需桌面标定 |
| 物体点云 `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

在线模型可选场景点云或物体点云，两者均能搭配手部点云。原始 `depth` 用于生成点云或离线分析，不能直接作为在线模型输入。

### 离线预检

`policy` 可以是可信检查点，也可以是含 `checkpoints/latest.pt` 的实验目录。`--print-config` 只显示声明值。`--check` 加载模型并运行[预检](../dexmani_real/deploy/preflight.py)，不连接设备、不执行推理。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy.py "$policy" --check --device cpu
```

核对任务名、观测字段、动作模式、控制频率和执行步数。预检与[开环评估](data.md#读取开环对照窗口)都会核对固定字段的单帧形状和动作维度。带内参的 RGB 须匹配训练分辨率，[配图来源](data.md#选择字段)不能冲突。物体点云须沿用训练时的物体顺序、点数和模板。

预检会提示视觉和触觉处理参数差异，运行时采用当前配置。自动选择相机时，序列号与外参的对应关系要等设备连接后才能确认。

### 连接真机

**完成[现场检查](../README.md#标定与真机准备)后再运行。** 正式命令沿用预检时的 `--config`、`--task-dir` 和标定参数。默认使用 `cuda:0`，最多 20 轮，每轮 60 秒。

```bash
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

- 省略 `--output` 与 `--record-raw` 时只在终端报告。`--output` 保存配置、逐轮结果和执行轨迹。
- 加 `--record-raw` 才会录制自主轨迹，每段从首次完整提交开始。未指定输出目录时写入 `rollouts/session_*`。

## 操作一轮

1. 待命时检查场景和姿态。需要回位时按 **H**，五指无接触时可按 **T** 校准触觉。
2. 按 **B**，等待观测就绪和首次模型预热。进入控制后开始计时，轮内等待、暂停和接管都计入时长。
3. **S** 或 **C** 结束本轮并保存已启用的录制。**D** 丢弃本轮录制和逐步轨迹，保留评估摘要。
4. **Q** 保存退出，**Esc** 请求软件急停。

## 执行模式

控制周期和每段最多执行的步数默认沿用检查点。`--action-steps` 控制每段最多执行多少步，优先于 `execution.action_steps`。`--inference-steps` 调整模型内部的采样步数，控制周期保持不变。

| 模式 | 请求与衔接方式 | 适用条件 |
| --- | --- | --- |
| `sync`（默认） | 当前段用完后请求，从新序列首步开始 | 建立基线，观察推理等待对动作连续性的影响 |
| `async` | 提前请求，切换时跳过推理期间已过去的控制拍 | 显式设置 `prefetch_steps`，预测须赶上预定交接拍 |
| `rtc` | 用旧序列的剩余动作引导预测，切换时扣除期间实际提交的旧前缀 | 模型支持 RTC，默认提前一步 |

例如第 0 拍发起首次请求且推理立即完成，`sync` 可在本拍执行第 0 步。`async` 和 `rtc` 最早在第 1 拍执行，此时前者取第 1 步，后者因尚未提交旧动作而取第 0 步。

下面是异步实验的 `experiment.py`。预检与执行都加 `--config experiment.py`。两种预取模式都要求 `future_steps ≥ 3`，预取步数为 1 到 `min(action_steps, future_steps - 2)`。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

### 提交时限与动作连续性

[预测时限](../dexmani_real/configs/deploy.py)从最新一拍中最早的必需动态输入算起。`execution.max_prediction_age_s` 默认 0.25 秒，覆盖组帧、推理、等待和首步提交。每完整提交一步，后续时限才增加一个控制周期。

- **本拍时间不足**时跳拍，不追发遗漏动作。预测过期或错过交接时，系统尝试保持，清空旧预测与历史，再用新观测预测。
- **物体跟踪或必需触觉暂时缺失**时，系统尝试保持并等待恢复。必需触觉持续缺失 1 秒会结束本轮。
- **目标或关节反馈过期、动作越界、逆解被拒、联合提交失败**会结束本轮。臂已发布而手部提交失败时会记录部分提交。过流或保持失败按[异常恢复流程](hand_retargeting.md#过流与通信异常)处理。

## 评测口径

用 `session_result.json` 中 `started_utc` 非空的轮次统计实际启动次数，包括提前结束和丢弃录制的轮次。**任务成功须按实验标准单独标注**，`duration_complete` 仅表示达到时限。自主完成和人工辅助完成分开统计。比较策略时固定初始条件、控制周期、推理步数、录制开关和随机种子。

| `session_*` 中的文件 | 用途 |
| --- | --- |
| `run_config.yaml` | 对照检查点、权重、训练和现场的观测处理参数 |
| `session_result.json` | 核对时长、结束原因、完整提交数、人工接管和提交故障 |
| `episode_001_trace.json` 等 | 追溯预测请求、选中的动作和提交时间 |
| `episode_*` | 启用 Raw 录制后，[核对图像、目标与实测](data.md#检查与真机回放) |

### 追溯某一步

在[执行轨迹](../dexmani_real/deploy/trace.py)中，用 `steps[].request_slot` 找到对应的 `requests` 记录，再用提交拍的 `control_ns` 对齐 Raw。异步首个请求可能早于 Raw 首行，人工接管步没有对应的预测请求。

`inference_ns` 包括模型线程组帧和预测。若要衡量从观测来源到首步手部 SDK 回包的延迟，用该步的 `hand_sdk_reply_ns` 减去请求的 `source_ns`。
