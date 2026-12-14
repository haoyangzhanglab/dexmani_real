# 策略部署与评估

[PolicySession](../dexmani_real/deployment/session.py) 加载策略，按检查点所需的输入准备观测，管理多轮真机评估。常规评估由策略全程控制。若要用 VR 接管并采集纠正示范，使用 [DAgger 入口](dagger.md)。

## 启动评估

在实验环境中安装 [dexmani_policy](https://github.com/haoyangzhanglab/dexmani_policy)，核对 xArm7 和 XHand 的[设备配置与标定](../README.md#标定与真机准备)。相机和任务资产按模型输入及录制需求准备。

| 实验需求 | 额外准备 |
| --- | --- |
| RGB、相机参数或 Raw 录制 | RealSense 相机。读取 `camera_extrinsic` 时需要当前相机外参 |
| 场景点云 `point_cloud` | RGB-D、相机外参和训练时的点云裁剪配置。启用去桌面时还需桌面标定 |
| 物体点云 `object_pointcloud` | RGB-D、相机外参和[任务资产](object_reconstruction.md)，用 `--task-dir` 指定任务目录 |
| 手部点云 `hand_pointcloud` | 实测臂手关节和手部模板。该字段无需相机，可搭配场景点云或物体点云 |

传入可信的检查点文件或包含 `checkpoints/latest.pt` 的实验目录。以下命令会连接真机并保存评测结果和 Raw。仅查看配置时运行 `python scripts/run_policy.py --print-config`，该命令不连接设备，也不加载检查点。

```bash
python scripts/run_policy.py /path/to/checkpoints/latest.pt \
  --num-episodes 20 --max-duration 60 \
  --record-raw --output rollouts/my_task
```

- 默认最多 20 轮，每轮 60 秒。`--max-duration none` 取消单轮时限。
- `--output DIR` 在 `DIR/session_*` 保存配置和结果，加 `--record-raw` 同时录制 Raw。只传 `--record-raw` 时写入 `rollouts/session_*`。两者都省略时仅在终端报告。
- 可用 `--config experiment.py` 加载[实验配置](../README.md#一份实验配置)，用 `--device`、`--weights`、`--inference-steps` 指定推理设备、权重和推理步数。

## 操作一轮

确认场景和起始姿态后按 **B**。程序等待所需观测有效，首次运行时预热模型，准备完成后进入控制。每轮结束会清空观测历史和动作计划。

| 按键 | 操作 |
| --- | --- |
| **B** | 开始新一轮 |
| **S** 或 **C** | 结束本轮，保留已启用的录制 |
| **D** | 结束本轮并丢弃录制，仍保留试次结果 |
| **Q** | 保存已启用的录制并退出会话 |
| **Esc** | 请求急停并退出 |
| **H** / **T** | 待命时按 **H** 回位。确认五指无接触后按 **T** 校准触觉 |

## 从观测到动作

1. [观测构建器](../dexmani_real/deployment/policy_inputs.py)按检查点选择字段，与[离线导出](data.md#字段与单位)共用关节顺序、坐标系和特征编码。历史不足时用首帧补齐，跳过控制周期后重新积累历史。
2. [模型](../dexmani_real/deployment/inference.py)根据观测历史预测动作序列。[调度器](../dexmani_real/deployment/scheduler.py)决定当前执行哪一步、何时请求下一段。发起推理前检查观测是否过期、操作者是否已请求停止。
3. [控制循环](../dexmani_real/deployment/rollout.py)将动作转换为关节目标，复核反馈和动作有效期后提交。`joint` 模式直接使用 19 维臂手关节角。`eef` 模式用 9 维末端位姿求解机械臂逆运动学，手部沿用预测的 12 个关节角。

每次推理预测的步数由模型决定。`execution.control_dt_s` 和 `execution.action_steps` 默认取自检查点，分别决定控制周期和每段最多执行多少步。

| `execution.mode` | 如何衔接两段预测 |
| --- | --- |
| `sync`（默认） | 当前段执行完后再请求下一段，等待期间可能没有新提交 |
| `async` | 提前请求下一段，按发起预测后经过的控制步数跳过已错过的动作 |
| `rtc` | 预取时把当前段的剩余动作作为前缀传给模型，按预取后实际提交的步数衔接 |

`async` 和 `rtc` 要求预测窗口至少有 3 步，`execution.prefetch_steps` 限制提前请求的步数。`rtc` 还需模型支持。比较延迟或成功率时，应固定执行模式、控制周期和录制设置。

### 视觉输入与中断

模型最多选用 `point_cloud` 和 `object_pointcloud` 中的一种。与 RGB 联用时，场景点云和 RGB 来自同一帧。物体点云使用最近一次有效的完整跟踪结果，RGB 仍取当前相机帧，两者可能有时间差。`depth` 可离线导出，当前部署入口不直接提供该模型输入。

物体点云缺失或过期，或 XHand 通信校验失败、正在等待新反馈时，程序暂停策略并请求保持，恢复后用新观测重新预测。关节反馈过期、场景点云失效、预测超时或录制所需的相机帧失效会结束本轮。

## 评测口径

- **实际轮数**按 `session_result.json` 中 `episodes` 里 `started_utc` 非空的条目统计。准备期间失败或取消不占轮数，进入控制后即使提前停止或丢弃录制也计入。
- **单轮时长**从进入控制开始计算，包括等待首个预测、暂停保持及人工干预。`termination_reason` 为 `duration_complete` 只表示达到时限。成功与否需按任务标准另行判定。
- **复现实验时**，在 `run_config.yaml` 中对照实际执行参数 `effective_parameters.execution`、训练预处理 `training_processing` 和现场预处理 `actual_processing`。触觉实验还要核对当轮的 `tactile_calibration`。启用录制后，可从试次结果的 `raw.path` 找到[原始轨迹](data.md)。
