# 策略部署与评估

一次[评估会话](../dexmani_real/experiments/evaluate.py)加载一个检查点，可以连续运行多轮。每轮从新的观测历史开始。DexMani Policy 预测一段动作，DexMani Real 按控制周期选择动作并提交臂手目标。

## 启动评估

先完成[真机准备](../README.md#标定与真机准备)。根据检查点的观测字段和录制需求准备设备。只使用关节状态且不录制时无需相机。

| 输入或录制需求 | 现场条件 |
| --- | --- |
| 关节状态、末端位姿、指尖位置 | xArm7 和 XHand 的实测关节反馈 |
| 触觉 | 对应的 XHand 触觉通道，偏置校准条件与训练一致 |
| `rgb`、相机参数或 Raw 录制 | RealSense。使用 `camera_extrinsic` 时还需要当前相机的外参 |
| `point_cloud` | RGB-D 和外参。裁剪、去桌面和采样配置与训练一致，启用去桌面时需桌面标定 |
| `hand_pointcloud` | 实测臂手关节和手部模板。另行核对模板点序与正运动学模型 |
| `object_pointcloud` | RGB-D、外参和跟踪后端。用 `--task-dir` 指定[任务资产](object_reconstruction.md#准备任务资产) |

部署时场景点云和物体点云最多选一种，均可搭配手部点云。`depth` 可离线导出，当前部署不支持直接输入深度图。场景点云检查点需要保存 `data_processing.point_cloud.config` 和单位 `xyz_unit=m`。

将 `policy` 换成可信的检查点文件或包含 `checkpoints/latest.pt` 的实验目录。**以下命令会连接真机。** 只查看配置时使用 `python scripts/run_policy.py --print-config`。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy.py "$policy" \
  --num-episodes 20 --max-duration 60 --output rollouts/pick_apple
```

默认使用 `cuda:0`，最多 20 轮，每轮限时 60 秒。`--max-duration none` 取消单轮时限。加 `--record-raw` 可保存[原始录制](data.md#raw-录制)。需要通过 VR 接管时使用 [DAgger 入口](dagger.md)。

## 操作一轮

1. 待命时检查场景和初始姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 开始。程序等待观测就绪，首次运行时预热模型，随后进入控制。
3. 按 **S** 或 **C** 结束本轮并保存已启用的录制。**D** 丢弃本轮录制，仍保留评估结果。
4. 按一次 **Q** 保存并退出会话，**Esc** 请求急停。

## 从观测到动作

[评估循环](../dexmani_real/experiments/rollout.py)根据检查点组织[历史观测](../dexmani_real/policy/inputs.py)，历史不足时用首帧补齐。模型给出一段预测后，[调度器](../dexmani_real/policy/scheduler.py)选择当前步，[解码器](../dexmani_real/policy/actions.py)将其转换为机器人目标。

| 训练标签 | 部署模式 | 一步动作 |
| --- | --- | --- |
| `action` | `joint` | 19 维，直接给出 7 个臂关节和 12 个手关节的绝对目标角 |
| `action_ee` | `eef` | 21 维，前 9 维为[末端位姿](data.md#字段与单位)，经逆运动学得到臂目标。后 12 维为手关节目标角 |

同时使用 RGB 和场景点云时，两者来自同一帧。物体点云可能来自较早的有效跟踪帧，Raw 录制的 RGB-D 也可能比推理所用图像更新。

跳过控制周期会清空观测历史。物体跟踪结果缺失或过期、XHand 等待新反馈时，系统尝试保持臂手，恢复后重新预测。关节反馈过期、场景点云失效或预测超时会结束本轮。

### 执行模式

[ExecutionConfig](../dexmani_real/config/deployment.py) 中的 `control_dt_s` 和 `action_steps` 默认取自检查点，分别决定控制周期和每次预测最多执行的步数。以 16 Hz 连续执行 8 步对应 0.5 秒，等待新预测会降低实际提交频率。

| `mode` | 相邻预测如何衔接 |
| --- | --- |
| `sync`（默认） | 当前动作段执行完再预测，等待期间没有新的策略目标 |
| `async` | 提前预测，按发起预测后经过的控制周期选择新序列中的动作 |
| `rtc` | 提前预测时把旧序列的剩余动作作为前缀，按实际完整提交的策略步数衔接 |

`async` 和 `rtc` 要求至少能预测未来 3 步，`rtc` 还要求模型支持 RTC。下面给出一个独立的 `experiment.py` 示例。运行时传入 `--config experiment.py`。已有现场配置时，只修改其中的 `execution`，保留设备和感知参数。

```python
from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig

CONFIG = RealConfig(
    execution=ExecutionConfig(mode="rtc", prefetch_steps=1, rtc_guidance_cap=10.0)
)
```

只比较 RTC 引导效果时，两组均使用 `rtc` 和相同的预取步数。将 `rtc_guidance_cap` 设为 `0.0` 可关闭引导，保留相同的动作衔接方式。

## 评测口径

上例将结果保存到 `rollouts/pick_apple/session_*`。开启 Raw 录制而未指定输出目录时，默认写入 `rollouts/session_*`。两者都未指定时只在终端报告。

- `run_config.yaml` 保存实际执行参数 `effective_parameters.execution`。对照 `training_processing` 和 `actual_processing`，核对训练与现场使用的观测处理方式。
- `session_result.json` 按轮记录结果。`episodes` 中 `started_utc` 非空的试次计入轮数，包括进入控制后提前结束或丢弃录制的试次。
- `duration_s` 从进入控制开始，包含等待预测、暂停和人工干预。**`duration_complete` 只表示达到时限。** 按任务标准另行判定成功率，将人工辅助与自主评估分开统计。

比较策略时，固定数据划分、动作表示、控制周期和执行模式，注明观测字段差异。对已启动且时长大于零的试次，用 `policy_submissions / duration_s` 计算每秒[完整提交](data.md#raw-录制)的策略目标数。`inference_ms` 衡量模型推理耗时，`observation_to_submission_ms` 从预测请求所用观测组装完成计至手部 SDK 回执，包含动作等待执行的时间。
