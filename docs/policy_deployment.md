# 策略部署与评估

[评估会话](../dexmani_real/deploy/evaluate.py)加载一次检查点，连续运行多轮。DexMani Policy 根据最近几拍观测预测一段动作，DexMani Real 逐拍选择目标、控制臂手并记录结果。需要用 VR 纠正时，从 [DAgger](dagger.md) 入口启动。

## 启动评估

### 准备输入

所有策略都需要 xArm7 和 XHand 的实测反馈。根据检查点的[观测字段](data.md#字段与单位)和是否录制 Raw 准备其他设备。

| 模型或录制需求 | 现场条件 |
| --- | --- |
| 关节、末端、指尖位置、手部点云 | 由实测关节和机器人模型生成。只用这些字段且不录制时无需相机 |
| 触觉 | 核对触觉通道及无接触校准条件是否与训练一致 |
| RGB、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需外参 |
| 场景点云 `point_cloud` | RGB-D、外参和训练时的点云处理配置。去桌面时还需桌面标定 |
| 物体点云 `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署) |

在线部署支持场景点云和物体点云二选一，两者都能搭配手部点云。原始 `depth` 只用于离线数据或生成点云。

### 离线预检

`policy` 可以是可信检查点，或包含 `checkpoints/latest.pt` 的实验目录。`--print-config` 只显示声明的配置，`--check` 会加载模型并运行[部署预检](../dexmani_real/deploy/preflight.py)，不连接设备、不执行推理。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy.py "$policy" --check --device cpu
```

核对输出中的任务名、输入字段、动作模式、控制频率和执行步数。使用标定 RGB 时须匹配训练分辨率，物体点云须匹配训练模板。自动选择相机时，实际序列号与外参的对应关系要等设备连接后才能确认。

### 连接真机

**完成[现场检查](../README.md#标定与真机准备)后再运行。** 将预检使用的 `--config`、`--task-dir` 和标定参数一并带到正式命令中。默认推理设备为 `cuda:0`，最多运行 20 轮，每轮 60 秒。

```bash
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

- 省略 `--output` 和 `--record-raw` 时只在终端报告。`--output` 保存配置和评估结果。
- 加 `--record-raw` 才会保存自主轨迹，首次完整提交后开始记录。未指定输出目录时写入 `rollouts/session_*`。
- `--max-duration none` 取消单轮时限。等待、暂停和人工接管都计入实际运行时长。

## 操作一轮

1. 待命时检查场景和姿态。需要回位时按 **H**，五指无接触时可按 **T** 校准触觉。
2. 按 **B**，等待观测就绪和首次模型预热。进入控制后开始计时。
3. 按 **S** 或 **C** 结束本轮并保存已启用的录制。按 **D** 丢弃本轮录制和逐步轨迹，保留评估摘要。
4. 按 **Q** 保存退出，**Esc** 请求软件急停。

## 从观测到动作

```mermaid
flowchart LR
    Obs["传感器与关节反馈"] --> History["观测历史"]
    History --> Model["策略推理"]
    Model -->|动作序列| Schedule["调度器"]
    Schedule -->|当前一步| Decode["动作解码"]
    Decode --> Robot["臂手联合提交"]
    Robot -->|后续实测| Obs
```

1. [组帧](../dexmani_real/deploy/inputs.py)选取最近 `n_obs_steps` 拍，历史不足时重复首帧。模型同时使用 RGB 和场景或物体点云时，两者取自同一相机帧。
2. [推理模块](../dexmani_real/deploy/model_interface.py)按请求时的历史预测 `future_steps` 步。[调度器](../dexmani_real/deploy/scheduler.py)决定何时请求新序列、何时切换以及本拍采用哪一步。
3. [动作解码](../dexmani_real/deploy/actions.py)直接使用 `action` 的 19 个关节角。对 `action_ee`，先将前 9 维末端位姿通过[逆运动学](../README.md#xarm7-末端跟随)转换为臂关节目标，再拼接 12 个手部目标角。
4. [控制循环](../dexmani_real/deploy/rollout.py)复核控制权、反馈与时限。只有完整提交的动作才计入执行步数，实际运动看设备反馈。

## 执行模式

控制周期和每次预测最多执行的步数默认来自检查点。`--action-steps` 覆盖 `execution.action_steps`，两者都优先于检查点。`--inference-steps` 调整模型内部的采样步数，控制周期保持不变。

| 模式 | 何时请求下一段 | 如何衔接 |
| --- | --- | --- |
| `sync`（默认） | 当前段用完后请求 | 从新序列首步开始 |
| `async` | 显式指定 `prefetch_steps`，提前请求 | 按发起预测后经过的控制拍数选步，跳过已过期的动作 |
| `rtc` | 默认提前一步，需要模型支持 | 用旧序列剩余动作引导预测，按期间实际提交的旧动作步数衔接 |

例如，预测期间经过两拍，只有一拍成功提交旧动作。`async` 按两拍推进，`rtc` 按一步推进。两种模式都要求 `future_steps ≥ 3`，预取步数在 1 到 `min(action_steps, future_steps - 2)` 之间。

以下示例保存为 `experiment.py`，预检和部署时加 `--config experiment.py`。其他选项见[执行配置](../dexmani_real/configs/deploy.py)和 `python scripts/run_policy.py --help`。

```python
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.real import RealConfig

CONFIG = RealConfig(execution=ExecutionConfig(mode="async", prefetch_steps=2))
```

### 提交时限与动作连续性

预测时效从最新一拍里最早的必需输入来源算起。`execution.max_prediction_age_s` 默认 0.25 秒，包含组帧、推理、等待和首步提交。每完整提交一步，后续时限才增加一个控制周期。等待期间读到更新的反馈不会延长原观测的有效期。

| 情况 | 控制行为 |
| --- | --- |
| 本拍余量不足 | 在臂目标发布前跳过本拍，不追发。首步以实测为起点，后续限制相邻目标变化率 |
| 预测过期、错过交接或物体跟踪暂时丢失 | 尝试保持，清除旧预测和历史，用新观测重新预测 |
| 手部反馈连续丢帧、必需触觉过期 | 请求保持并等待恢复。必需触觉持续缺失 1 秒会结束本轮 |
| 旧目标或关节反馈过期、动作越界、逆解被拒、联合提交失败 | 结束本轮。若臂已发布而手部提交失败，保留部分提交记录 |
| 手部过流或保持失败 | 停止继续写手，按[异常恢复流程](hand_retargeting.md#过流与通信异常)检查现场 |

## 评测口径

按 `started_utc` 非空统计实际启动的轮次，包括提前结束和丢弃录制的轮次。`duration_complete` 表示达到时限。**任务成功须按实验标准单独标注，自主完成和人工辅助完成分开统计。** 比较模型时固定初始条件、控制周期、推理步数、录制开关和随机种子。`--seed` 默认 0，每轮重置一次。

| `session_*` 中的文件 | 用途 |
| --- | --- |
| `run_config.yaml` | 核对检查点、模型权重、生效参数与观测处理 |
| `session_result.json` | 查看逐轮时长、结束原因、完整提交数、人工接管和提交失败记录 |
| `episode_001_trace.json` 等 | 对照模型请求、选中的动作和提交时间 |
| `episode_*` | 启用录制后，用于核对[图像、目标与实测轨迹](data.md#检查与真机回放) |

### 追溯某一步

在轨迹文件的 `steps` 中按 `request_slot` 回查 `requests` 的输入历史，用 `control_ns` 对齐 Raw 的 `timing/rows`。`inference_ns` 反映组帧与推理耗时，首步的 `hand_sdk_reply_ns - source_ns` 反映从观测来源到手部回包的时间。两者都不能表示机器人到位时间。
