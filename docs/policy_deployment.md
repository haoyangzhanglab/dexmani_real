# 策略部署与评估

[部署会话](../dexmani_real/deployment/session.py)加载一次检查点，按模型需要准备传感器，随后运行多轮评估。每轮从新的观测历史开始。需要操作者参与纠正时，使用 [DAgger 采集入口](dagger.md)。

## 启动评估

在真机环境中安装 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy)，完成 xArm7 和 XHand 的[真机准备](../README.md#标定与真机准备)。传感器和任务资产由观测字段及录制需求决定。

| 输入或用途 | 需要准备 |
| --- | --- |
| `joint_state`、`eef_pose`、`fingertip_xyz` | 读取实测关节角，末端和指尖特征再由正运动学计算，无需相机 |
| `hand_pointcloud` | 与训练一致的[手部模板](object_reconstruction.md)，该字段本身无需相机 |
| 触觉 | 支持触觉反馈的 XHand SDK，核对训练和现场的偏置校准条件 |
| RGB、相机参数或 Raw 录制 | RealSense 相机。使用 `camera_extrinsic` 时需对应相机的外参 |
| `point_cloud` | RGB-D、相机外参、点云裁剪与采样配置。启用去桌面时还需桌面标定 |
| `object_pointcloud` | RGB-D、相机外参、跟踪后端和[任务资产](object_reconstruction.md)。用 `--task-dir` 指定任务目录 |

传入可信的检查点文件或包含 `checkpoints/latest.pt` 的实验目录。`python scripts/run_policy.py --print-config` 只显示声明的配置，不加载模型或连接设备。**下面的评估命令会连接真机。**

```bash
python scripts/run_policy.py /path/to/checkpoints/latest.pt \
  --num-episodes 20 --max-duration 60 \
  --output rollouts/my_task --record-raw
```

默认最多 20 轮，每轮 60 秒。`--max-duration none` 取消单轮时限。可用 `--config experiment.py` 指定[实验配置](../README.md#一份实验配置)，用 `--device` 选择推理设备，默认 `cuda:0`。

`--output` 保存配置和评估结果，`--record-raw` 额外录制轨迹。只传录制选项时写入 `rollouts/session_*`，两者都省略时仅在终端报告。

## 操作一轮

1. 待命时检查场景和初始姿态。按 **H** 回位，五指无接触时可按 **T** 校准触觉。
2. 按 **B** 开始。程序等待观测就绪，首次运行时预热模型。进入控制后开始计时。
3. 按 **S** 或 **C** 结束本轮并保留已启用的录制。按 **D** 丢弃录制，仍保留试次结果。等程序重新就绪后再开始下一轮。
4. 按 **Q** 保留录制并退出会话，按 **Esc** 请求急停。

## 从观测到动作

[评估循环](../dexmani_real/deployment/rollout.py)按控制周期读取观测。[输入模块](../dexmani_real/deployment/observations.py)按模型要求组织历史帧，历史不足时用首帧补齐。[模型](../dexmani_real/deployment/inference.py)预测一段动作，[调度器](../dexmani_real/deployment/scheduler.py)选择当前动作，再由[解码器](../dexmani_real/deployment/actions.py)转换成臂手关节目标。

| 动作模式 | 训练字段 | 解码方式 |
| --- | --- | --- |
| `joint` | `action` | 7 个臂关节目标和 12 个手关节目标，均为绝对角度 |
| `eef` | `action_ee` | 将 9 维[末端位姿](data.md#字段与单位)通过逆运动学转换成臂关节目标，手部使用预测的 12 个关节角 |

仅当臂手目标[完整提交](data.md#raw-录制)后，才更新末端控制参考。[执行配置](../dexmani_real/config/deployment.py)中的 `control_dt_s` 和 `action_steps` 默认取自检查点，分别决定控制周期和每段预测最多执行的步数。`execution.mode` 决定两段预测如何衔接。

| 模式 | 下一段预测如何开始 |
| --- | --- |
| `sync`（默认） | 当前段执行完再预测，等待期间可能没有新目标 |
| `async` | 提前预测，按发起预测后经过的控制周期定位当前动作 |
| `rtc` | 提前预测时把当前段剩余动作作为前缀传给模型，切换时按实际提交的步数衔接 |

后两种模式要求预测窗口至少有 3 步，`rtc` 还需要模型支持。跳过控制周期会清空观测历史，并缩短动作序列剩余的可用时间。

### 视觉输入与中断

场景点云和物体点云最多选一种，均可搭配手部点云。`depth` 可[离线导出](data.md#字段与单位)，当前部署入口不直接提供深度图作为模型输入。

- **场景点云**与模型使用的 RGB 来自同一帧。现场使用 `RealConfig.pointcloud`，检查点需保留导出时的 `data_processing.point_cloud.config` 和米制标记 `xyz_unit=m`。
- **物体点云**使用最近一次有效的完整跟踪结果，可能早于当前 RGB。
- **Raw 录制**保存采集时读到的 RGB-D，可能与模型点云的来源帧不同。

物体点云缺失或过期，或 XHand 通信校验失败后仍在等待新反馈时，程序会尝试保持臂手，恢复后重新预测。关节反馈过期、场景点云失效、预测超时或录制所需的相机帧失效会结束本轮。

## 评测口径

上例在 `rollouts/my_task/session_*` 中保存两份实验记录。各轮的 `raw.path` 指向已保存的[原始轨迹](data.md)。

- `run_config.yaml` 记录实际执行参数 `effective_parameters.execution`。对比 `training_processing` 和 `actual_processing`，核对训练与现场的点云设置。
- `session_result.json` 的 `episodes` 保存每次尝试的时长、停止原因、跳过的控制周期数和推理耗时。统计轮数时只计 `started_utc` 非空的条目。准备期间取消或失败不占轮数，进入控制后提前结束或丢弃录制仍计入。

单轮时长包含等待首个预测、暂停和人工干预。`duration_complete` 只表示达到时限。**任务成功率需按实验标准另行判定**，比较自主策略时应将人工干预轮次单独统计。
