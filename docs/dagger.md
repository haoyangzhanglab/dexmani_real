# DAgger 人工干预采集

每轮从策略控制开始。当策略偏离预期时，用 VR 接管、完成纠正，再交还策略。可以在一轮中多次接管。训练时只使用人工纠正的连续段。

## 启动会话

在[策略部署](policy_deployment.md)所需的设备和模型之外，准备 RGB-D 相机、VR 设备并完成 [VR 朝向标定](hand_retargeting.md#采集示教)。启动后保持右手可见，按提示完成骨长标定。

```bash
python scripts/run_policy_with_dagger.py /path/to/checkpoints/latest.pt \
  --output rollouts/my_task
```

该入口自动启用 Raw 录制。需要指定朝向标定时用 `--vr-transform`，物体点云策略还需 `--task-dir`。人工控制沿用策略控制周期，接管和交还的等待时间计入[单轮时长](policy_deployment.md#评测口径)。

## 接管与交还

| 阶段 | 操作者怎么做 | 系统如何交接 |
| --- | --- | --- |
| 策略执行 | 按 **B** 开始，观察策略动作 | 按当前观测预测并执行动作 |
| 请求接管 | 按 **V**，保持右手可见、手形稳定 | 清除旧动作计划，保持臂手，等待设备停稳和人手姿态稳定 |
| 人工纠正 | 看到「人工控制已接管」后再动作 | 以接管时的实测臂手姿态为起点，按腕姿和手形的相对变化控制机器人，记录人工示范 |
| 交还策略 | 再按 **V**，等待策略恢复 | 结束当前干预段，保持至臂手停稳，用新观测重新预测，复核停稳状态后提交第一条策略动作 |

按 **S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部干预，**Q** 保存并退出，**Esc** 请求急停。待命时的回位和触觉校准与[常规评估](policy_deployment.md#操作一轮)相同。

若接管一直在等待，先确认机器人已停稳，右手在追踪范围内且手指没有持续屈伸。物体跟踪暂停期间不接受新的接管请求。人工控制时遇到腕姿跳变、VR 断连或手部反馈中断，[交接逻辑](../dexmani_real/deployment/dagger.py)会尝试保持并重新建立映射。等待期间不要提前做纠正动作。

## 导出干预

上例将本次会话保存到 `rollouts/my_task/session_*`。省略 `--output` 时默认写入 `rollouts/session_*`。每轮最多生成一份 Raw。策略动作和交接保持不写入 Raw，没有完整人工提交的轮次只保留试次结果。

将直接包含 `episode_*` 的会话目录传给导出脚本。下面的命令为每个连续干预段生成一条关节动作轨迹。

```bash
python scripts/export_zarr.py /path/to/session_dir \
  --fields joint_state action --output datasets/my_task_dagger.zarr
```

例如，一轮内完成两次接管，每次干预都连续录制，则保存一份 Raw，导出两条训练轨迹。合并示教与干预数据前，核对任务、控制周期、[字段和动作表示](data.md#字段与单位)。若需 `object_pointcloud`，先为干预录制做[离线标注](object_reconstruction.md)。
