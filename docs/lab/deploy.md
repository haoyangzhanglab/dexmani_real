# 策略执行与人工接管

选择入口取决于实验问题。测量自主表现用 `run_policy.py`，默认只写会话报告。采集人工纠正用 `run_policy_with_dagger.py`，默认录制 RGB-D，需要配置 VR。两者都要求启用 XHand。

## 1. 离线核对训练与部署设置

先安装[推理依赖](../setup.md)。仅加载可信的模型文件。也可以传入训练目录，此时读取其 `checkpoints/latest.pt`。将下列路径换为实际文件。

```bash
MODEL=experiments/lift_cube/checkpoints/latest.pt
python scripts/run_policy.py "$MODEL" --config workcell.yaml --check
python scripts/run_policy_with_dagger.py "$MODEL" --config workcell.yaml --check
```

`--check` 会加载模型并检查动作定义、观测形状、控制周期、预处理与所需资源。物体点云策略还需显式提供 `--task-dir tasks/lift_cube`。DAgger 预检也会准备 VR 映射。若缺少文件，先核对当前工位的标定目录。`--print-config` 与 `--check` 互斥，前者在加载模型前退出。

检查点决定输入次序和动作空间。`joint` 产生 19 维关节目标，`eef` 产生 21 维末端位姿与手指目标，由在线 IK 计算臂关节。训练配置启用 EMA 时加载 EMA 权重，否则加载原始权重。启动输出会列出任务、权重、动作模式、频率与步数。

## 2. 选择动作块的衔接方式

策略一次预测多个未来动作。`execution.control_dt_s` 默认沿用训练周期，显式填写也必须匹配。`execution.action_steps` 决定每次计划使用多少步，`run.inference_steps` 控制模型采样步数。两者省略时沿用检查点。

将下表中的一行配置合并到 `workcell.yaml`，切换模式时替换整个 `execution` 示例。

| 模式 | YAML 示例 | 推理和执行的关系 |
| --- | --- | --- |
| 同步 | `execution: {mode: sync}` | 等待当前预测，按已提交动作推进块内位置。 |
| 异步 | `execution: {mode: async, prefetch_steps: 1}` | 旧块还剩少量步骤时预取下一块。按控制时隙选择动作，跳过已过去的时隙。 |
| RTC | `execution: {mode: rtc}` | 预测时把旧块剩余动作作为前缀。衔接时只跳过预取期间已经完整提交的前缀步数。 |

异步与 RTC 都需要 `future_steps ≥ 3`。预取步数从 1 到 `min(n_action_steps, future_steps - 2)`。RTC 还要求模型支持该模式，默认预取 1 步、引导上限 10，见 [RTC 预设](../../dexmani_real/configs/presets/rtc.yaml)。

首步预算从观测的来源时间开始计算。默认 `max_prediction_age_s` 为 0.25 秒，手部提交预留 0.015 秒。若预取、等待与推理已耗尽预算，即使刚拿到结果也可能过期。遇到 `prediction_expired` 先核对传感器延迟和推理耗时，`prediction_timeout` 另受 `policy_stall_timeout_s` 限制，默认 1 秒。

## 3. 在工位运行一轮

**下列命令会连接真机，二选一。** 完成[工位检查](calibrate.md)后，在 `workcell.yaml` 中将 `run.device` 改为实际推理设备（如 `cuda:0`），然后重复预检。确认 `run.num_episodes` 为 1、`run.max_duration_s` 为 30，省略这两项时默认运行 20 轮、每轮最多 60 秒。首次按 `B` 开始时才用实际观测预热。

```bash
python scripts/run_policy.py "$MODEL" --config workcell.yaml --record state
```

```bash
python scripts/run_policy_with_dagger.py "$MODEL" --config workcell.yaml --record rgbd
```

录制模式决定保存哪些数据。即使选择 `state` 或自主运行的 `none`，使用视觉输入的模型仍需相机。待机回位、触觉标定和结束按键同[示教](teleop.md)。将 `run.max_duration_s` 设为 `"none"` 可取消策略轮次时限，需另行结束该轮。

### 人工接管的操作顺序

1. 策略运行中按 `V`。进入 `TAKEOVER_PENDING`，旧预测失效，系统请求保持。等待停稳和 VR 锚定，进入 `EXPERT` 后再接手。
2. 若需调整姿势，按空格进入 `EXPERT_PAUSED`，按 `V` 重新锚定并恢复人工控制。接管沿用策略频率。
3. 人工控制中再次按 `V` 交还。`RETURN_PENDING` 等待停稳，`RETURNING` 使用新的观测生成动作，首步经复核并提交后回到 `RUNNING`。若无法恢复，按 `S` 结束本轮并检查原因。

## 4. 判断这轮能回答什么问题

默认输出为 `rollouts/session_<UTC时间>/`。`run_config.yaml` 保存本次配置，`session_result.json` 汇总每轮结束原因、错误、提交数和录制状态。启用录制并保存后，Raw 位于同级 `episode_001/` 等目录。

`assisted=true` 表明存在专家提交，或失败的专家命令已经发布给机械臂。仅有结果不明的专家提交时可为 `null`。统计自主成功率时把人工干预、未知结果和任务是否成功分开记录，任务成功需要独立判据。导出纠正数据时只取满足回执条件的专家新目标。

[合并示教与纠正片段](../data/export.md) · [动作调度实现](../../dexmani_real/policies/action_chunking.py) · [实验手册](../README.md)
