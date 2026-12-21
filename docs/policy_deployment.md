# 策略部署与真机评估

一次[评估会话](../dexmani_real/deploy/evaluate.py)加载一个检查点，可连续运行多轮。DexMani Policy 根据观测历史预测一段动作，DexMani Real 逐拍选择目标并执行。需要在运行中用 VR 纠正时，使用 [DAgger](dagger.md)。

## 启动评估

### 离线预检

`policy` 可以是可信的检查点文件或含 `checkpoints/latest.pt` 的实验目录。`--check` 加载模型并[核对部署配置](../dexmani_real/deploy/preflight.py)，不连接设备或执行推理。检查模型预测质量请使用[开环对照](data.md#开环对照)。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy.py "$policy" --check --device cpu
```

确认任务名、[输入字段与动作表示](data.md#字段与单位)、控制频率和每次执行步数。所有策略都需要 xArm7 和 XHand 的关节反馈。按检查点的输入和录制需求准备其他设备。

| 输入或录制需求 | 运行条件 |
| --- | --- |
| 关节、末端、指尖、手部点云 | 由关节反馈和机器人模型生成。无其他视觉需求且不录 RGB-D 时可不接相机 |
| 触觉 | 核对触觉通道和无接触校准条件 |
| RGB、相机参数或 RGB-D 录制 | 连接 RealSense，核对序列号和分辨率。使用外参时确认相机安装位置 |
| 场景点云 | 需要原生 RGB-D 和外参。默认去除桌面，需提供桌面标定 |
| 物体点云 | 需要 RGB-D、外参和跟踪后端。预检与执行均加 `--task-dir` 指向[训练时的任务资产](object_reconstruction.md#在线部署) |

在线策略可使用场景点云或物体点云，不能同时输入两者。两者均可搭配手部点云。原始 `depth` 不能直接作为在线输入。预检提示预处理参数有差异时，先核对现场配置与训练数据是否一致。自动选择相机时还需在连接后核对外参。

### 连接真机

**完成[现场检查](../README.md#标定与真机准备)后再运行。** 沿用预检时的实验配置和标定。默认在 `cuda:0` 上推理，最多运行 20 轮，每轮 60 秒。

```bash
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

1. 待命时检查场景与姿态。确认回位路径畅通后按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 开始，等待观测就绪和首次模型预热。进入控制后开始计时，等待、暂停和人工接管都计入单轮时长。
3. **S** 或 **C** 保存并结束本轮。**D** 丢弃本轮录制和逐步轨迹，保留评估摘要。**Q** 保存退出，**Esc** 请求软件急停。

普通评估默认保存运行配置和逐轮结果。加 `--record-raw` 保存自主轨迹，加 `--trace` 记录预测和实际选用的动作。`--no-record-rgbd` 只关闭 Raw 图像录制，模型仍会读取所需的视觉输入。

## 从观测到动作

1. [观测模块](../dexmani_real/deploy/inputs.py)组装检查点要求的历史帧，历史不足时重复首帧。视觉特征沿用原图像的来源时间，与点云配套的 RGB 来自同一帧。
2. [模型接口](../dexmani_real/deploy/model_interface.py)返回动作序列，[调度器](../dexmani_real/deploy/scheduler.py)选择本拍执行的动作，并决定何时请求下一段预测。
3. [动作解码](../dexmani_real/deploy/actions.py)将 `action` 解释为 19 个绝对关节角。对于 `action_ee`，先通过逆运动学将前 9 维末端位姿转换为 7 个臂关节角，再与 12 个手部目标角组合。
4. [控制循环](../dexmani_real/deploy/rollout.py)复核控制权、反馈和时限，经过[设备入口](../dexmani_real/devices/robot.py)提交臂手目标。后续实测进入下一拍观测。

## 执行模式

默认沿用检查点的控制周期和每段执行步数。`--action-steps` 控制一段预测最多执行多少步，`--inference-steps` 调整模型内部采样步数。两者都不会改变控制频率。

| 模式 | 请求时机 | 切换到新序列时 |
| --- | --- | --- |
| `sync`（默认） | 当前段执行完再请求 | 从首步开始 |
| `async` | 提前请求，需指定 `prefetch_steps` | 跳过请求后已经过去的控制拍 |
| `rtc` | 用剩余动作引导预测，需模型支持 | 跳过请求后实际提交的旧序列前缀 |

使用异步模式时，可将以下内容保存为 `experiment.py`，预检和执行均加 `--config experiment.py`。可用的预取步数取决于预测长度和执行步数。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

### 时限与中断

[预测时限](../dexmani_real/configs/deploy.py)从最新一拍中最早的必需动态输入算到首步提交确认，涵盖观测组装、推理和等待。默认首步时限为 0.25 秒。

- 本拍时间不足时跳拍，不追发。预测过期或错过交接时，系统尝试保持，清空旧预测和历史，用新观测重新预测。
- 物体跟踪或必需触觉暂时缺失时，系统尝试保持并等待恢复。必需触觉持续缺失会结束本轮。
- 目标或关节反馈过期、动作越界、逆解被拒或联合提交失败时，本轮停止。XHand 单独过流只打印提示，策略仍可继续推理和下发目标，详见[过流与通信异常](hand_retargeting.md#过流与通信异常)。

## 评测口径

每次会话在输出目录下生成 `session_*/`。用 `run_config.yaml` 核对实验条件，用 `session_result.json` 统计结果。比较模型时固定初始场景、控制周期、推理设置、录制选项和随机种子。

| 关注项 | 如何解读 |
| --- | --- |
| 实际启动轮次 | `started_utc` 非空，包括提前结束和丢弃录制的轮次 |
| 任务成功 | 先约定任务标准，再人工标注 `success`。`duration_complete` 仅表示达到时限 |
| 人工辅助 | 人工臂目标一经发布即记为 `assisted=true`，即使随后手部提交失败。`null` 需复核 |
| 提交步数 | `policy_submissions` 和 `expert_submissions` 分别统计策略与人工完整提交的步数。一次接管可包含多步 |

报告自主成功率时单独列出人工辅助轮次和待复核轮次。排查单步异常时，在 `--trace` 生成的轨迹中查找对应预测，并按 `control_ns` 与 [Raw](data.md#raw-录制) 对齐。
