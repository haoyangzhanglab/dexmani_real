# 策略部署与评估

一次[评估会话](../dexmani_real/experiments/evaluate.py)加载一个检查点，可以连续运行多轮。每轮从新的观测历史开始。DexMani Policy 根据历史观测预测一段动作，DexMani Real 按控制周期选择动作、解码并提交臂手目标。

## 启动评估

先完成[安装](../README.md#安装与配置)和[真机准备](../README.md#标定与真机准备)，再根据模型输入和录制需求准备设备。

| 模型输入或录制需求 | 现场条件 |
| --- | --- |
| 关节状态、末端位姿、指尖位置 | xArm7 和 XHand 的实测关节反馈 |
| 触觉 | 支持相应触觉通道的 XHand，核对训练与现场的偏置校准条件 |
| `rgb`、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需匹配当前相机的外参 |
| `point_cloud` | RGB-D 和相机外参。裁剪和采样与训练保持一致，启用去桌面时需桌面标定 |
| `hand_pointcloud` | 与训练一致的手部模板和运动学模型，该字段本身无需相机 |
| `object_pointcloud` | RGB-D、相机外参和跟踪后端。用 `--task-dir` 指定[任务资产](object_reconstruction.md#准备任务资产) |

场景点云与物体点云最多选一种，均可搭配手部点云。`depth` 可离线导出，部署时不直接作为模型输入。使用场景点云时，检查点须保留预处理配置 `data_processing.point_cloud.config` 与单位 `xyz_unit=m`。

以下命令使用[训练得到的 DP3 策略](data.md#训练-dp3)。将 `policy` 换成可信的检查点文件或包含 `checkpoints/latest.pt` 的实验目录。**运行命令会连接真机。** 仅核对本地配置时使用 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

默认使用 `cuda:0`，最多 20 轮，每轮限时 60 秒。`--max-duration none` 取消单轮时限。加 `--record-raw` 可保存[原始录制](data.md#raw-录制)。需要用 VR 接管时改用 [DAgger 入口](dagger.md)。

## 操作一轮

1. 待命时检查场景和初始姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 开始。程序等待观测就绪，首次运行时预热模型，随后进入控制。
3. 按 **S** 或 **C** 结束本轮并保留已启用的录制。**D** 丢弃本轮录制，仍保留评估结果。
4. 按 **Q** 保留录制并退出会话，**Esc** 请求急停。

## 从观测到动作

[评估循环](../dexmani_real/experiments/rollout.py)按检查点要求组织[历史观测](../dexmani_real/policy/inputs.py)，不足时用首帧补齐。模型预测动作序列，[调度器](../dexmani_real/policy/scheduler.py)选取当前步，[动作解码器](../dexmani_real/policy/actions.py)将其转换为关节目标。

| 训练标签 | 部署模式 | 一步动作 |
| --- | --- | --- |
| `action` | `joint` | 19 维，直接使用 7 个臂关节和 12 个手关节的绝对目标角 |
| `action_ee` | `eef` | 21 维，前 9 维为[末端位姿](data.md#字段与单位)，经逆运动学得到臂目标。后 12 维为手关节目标角 |

[执行配置](../dexmani_real/config/deployment.py)中的 `control_dt_s` 和 `action_steps` 默认取自检查点，分别决定控制周期和每次预测最多执行的步数。例如以 16 Hz 连续执行 8 步，对应 0.5 秒。可在[实验配置](../README.md#实验配置)中设置 `execution.mode`，决定相邻预测如何衔接。

| 模式 | 预测与执行 |
| --- | --- |
| `sync`（默认） | 当前动作段执行完再预测，等待期间可能没有新目标 |
| `async` | 提前预测，按发起预测后经过的控制周期选择新序列中的动作 |
| `rtc` | 提前预测时把当前序列的剩余动作作为前缀，切换时按实际提交的步数衔接 |

`async` 和 `rtc` 要求至少能预测未来 3 步，`rtc` 还需模型支持。

### 观测时序与中断

跳过控制周期会清空观测历史。物体点云缺失或过期、XHand 等待新反馈时，系统尝试保持臂手，恢复后重新预测。关节反馈过期、场景点云失效或预测超时会结束本轮。

模型同时使用 RGB 和场景点云时，两者来自同一帧。物体点云可能来自更早的有效跟踪帧。Raw 保存录制时读取的 RGB-D，分析视觉延迟时需区分这些来源。

## 评测口径

`--output` 指定结果根目录，上例会创建 `rollouts/pick_apple/session_*`。仅指定 `--record-raw` 时写入 `rollouts/session_*`，两项都省略时仅在终端报告。

- `run_config.yaml` 保存实际执行参数，以及训练与现场的预处理配置。对比实验时核对 `training_processing` 与 `actual_processing`。
- `session_result.json` 的 `episodes` 记录每次尝试的时长、停止原因、跳过的控制周期和推理耗时。仅 `started_utc` 非空的试次占用评估轮数，包括进入控制后提前结束或丢弃录制的试次。

计时从进入控制开始，包含等待首次预测、暂停和人工干预。**`duration_complete` 仅表示达到时限。** 成功率按任务标准另行判定，人工接管轮次应与自主评估分开统计。
