# DAgger 人工纠正

策略先执行任务，操作者在需要纠正时通过 VR 接管，完成示范后再交还策略。一轮可以多次接管。**只有人工控制期间[完整提交](data.md#raw-录制)的目标及对应观测会写入 Raw。** 策略运行和交接等待都不产生示范标签。

## 启动会话

按[策略部署](policy_deployment.md#启动评估)准备模型和真机，完成 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。此入口自动录制 RGB-D，即使策略只读取关节状态，也需要 RealSense。启动时保持右手可见，按提示完成骨长标定。

```bash
python scripts/run_policy_with_dagger.py /path/to/checkpoints/latest.pt \
  --output rollouts/pick_apple
```

人工控制沿用策略的控制周期。使用物体点云时，仍需传入 `--task-dir`。接管、交还和等待均计入[单轮时长](policy_deployment.md#评测口径)。

## 接管与交还

| 阶段 | 操作 | 控制权变化 |
| --- | --- | --- |
| 自主运行 | 按 **B** 开始 | 策略根据观测预测并执行动作 |
| 请求接管 | 按 **V**，保持右手可见、手形稳定 | 停用旧预测，等待臂手停稳并建立映射 |
| 人工纠正 | 看到“人工控制已接管”后再动作 | 机器人跟随腕姿和手形的相对变化，开始记录示范 |
| 交还策略 | 再按 **V** | 结束示范段，停稳后用新观测预测，保持至首条新策略动作提交 |

[接管模块](../dexmani_real/experiments/dagger.py)以接管时的实测手姿为起点。[手部映射](../dexmani_real/teleop/vr.py)将人手重定向后的关节角变化量叠加到 XHand 的起始关节角上。这样，即使操作者的初始手形与机械手不同，也能从当前抓握状态接手。

策略因物体跟踪中断而暂停时，无法发起新的接管。人工控制中若腕姿跳变、VR 断连或手部反馈短暂中断，程序会尝试保持并重新建立映射。等接管提示重新出现后再继续。

按 **S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部干预，**Q** 保存并退出，**Esc** 请求急停。

## 导出纠正数据

每轮最多保存一份 Raw。若没有完整提交的人工动作，该轮只有评估记录。重新接管或跟踪中断会分段，每段独立导出为一条训练轨迹。

将 `session` 换成实际会话目录。下面沿用[示教数据的 DP3 末端策略配置](data.md#导出训练数据)，需要相机外参与桌面标定。

```bash
session=rollouts/pick_apple/session_YYYYMMDD_HHMMSS
python scripts/export_zarr.py "$session" \
  --fields joint_state point_cloud action_ee --output datasets/pick_apple_dagger.zarr
```

采集程序不会自动合并数据或更新模型。下一轮训练前，核对纠正数据与原示教的任务名、控制周期、观测字段和动作表示。若使用 `object_pointcloud`，先对纠正录制做[离线标注](object_reconstruction.md#标注与导出)。
