# DAgger 人工干预采集

策略先执行任务。需要纠正时，操作者通过 VR 接管臂手，完成示范后再交还策略。一轮可以多次接管。**只有人工控制期间[完整提交](data.md#raw-录制)的动作及对应观测才会写入示范。**

## 启动会话

先按[策略部署](policy_deployment.md#启动评估)准备模型和真机，再完成 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。此入口自动录制 Raw，即使策略只读取关节状态，也要连接 RGB-D 相机。启动时保持右手可见，按提示完成骨长标定。

```bash
python scripts/run_policy_with_dagger.py /path/to/checkpoints/latest.pt \
  --output rollouts/my_task
```

人工控制沿用策略的控制周期。若模型使用物体点云，仍需指定 `--task-dir`。接管、交还和等待都计入[单轮时长](policy_deployment.md#评测口径)。

## 接管与交还

| 阶段 | 操作 | 机器人响应 |
| --- | --- | --- |
| 策略执行 | 按 **B** 开始，观察策略动作 | 根据当前观测预测并执行动作 |
| 请求接管 | 按 **V**，保持右手可见、手形稳定 | 停用旧预测，保持臂手，等待设备停稳和手形稳定 |
| 人工纠正 | 看到“人工控制已接管”后再动作 | 以接管时的实测姿态为起点，跟随腕姿和手形的相对变化 |
| 交还策略 | 再按 **V**，等待策略恢复 | 结束示范段，停稳后用新观测预测，保持到首条新策略动作完整提交 |

[接管模块](../dexmani_real/deployment/dagger.py)同时记录操作者的初始手形和 XHand 的实测关节角。随后，[VR 控制器](../dexmani_real/teleop/controller.py)将人手重定向后的关节角变化量叠加到 XHand 的起始关节角上。这样，即使双方手形不同，也能从当前抓握姿态接手。

策略因物体跟踪中断而暂停时，[评估循环](../dexmani_real/deployment/rollout.py)不接受新的接管请求。人工控制期间若腕姿跳变、VR 断连或手部反馈中断，程序会尝试保持并重新建立映射。等接管提示重新出现后再继续。

按 **S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部干预，**Q** 保存并退出，**Esc** 请求急停。待命操作与[常规评估](policy_deployment.md#操作一轮)相同。

## 导出干预

上例将会话写入 `rollouts/my_task/session_*`。每轮最多生成一份 Raw。若没有完整提交的人工动作，该轮只有评估记录。将直接包含 `episode_*` 的会话目录传给导出脚本。

```bash
python scripts/export_zarr.py /path/to/session_dir \
  --fields joint_state action --output datasets/my_task_dagger.zarr
```

例如，一轮接管两次，第一次连续录制 20 行，第二次连续录制 15 行。保存后得到一份 Raw，导出两条轨迹，`meta/episode_ends` 为 `[20, 35]`。若接管期间发生跟踪暂停或跳过控制周期，恢复录制后会另起一段。

下一轮训练前，核对人工纠正与原示教的任务名、控制周期、[观测字段和动作表示](data.md#字段与单位)。使用 `object_pointcloud` 时，还需要对干预录制做[离线标注](object_reconstruction.md#标注与导出)。
