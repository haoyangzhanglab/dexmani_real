# VR 示教与手部重定向

右腕相对运动控制 xArm7 末端，右手的 21 个关键点决定 XHand 的 12 个关节目标。两路映射分开求解，因此操作者可以在手腕静止时调整抓握。

## 采集示教

默认录制需要 xArm7、XHand、VR 和 RealSense。先完成[真机准备](../README.md#标定与真机准备)。若训练会用到场景或物体点云，采集前确认相机外参与当前安装位置一致。

### 对齐 VR 朝向

在 Hand Tracking Streamer 中启用头部追踪，面向机器人基座的 +X 方向，按提示保持朝向稳定。若改用右腕作参考，给命令加 `--ref wrist`，伸直右臂指向 +X。

```bash
python scripts/calibrate_vr_heading.py
```

### 录制一轮

启用右手追踪，清空机械手周围的空间。**启动采集程序时 XHand 会先回位。** 按提示让右手保持清晰可见，程序会估计指骨长度和掌宽，无需刻意伸直手指。

```bash
python scripts/collect_teleop.py pick_apple
```

| 阶段 | 操作 |
| --- | --- |
| 待命 | 按 **H** 先让手部回位，再让机械臂回位。需要校准触觉时，确认五指无接触再按 **T** |
| 开始 | 右手处于舒适位置时按 **B**，等待机器人开始跟随 |
| 结束本轮 | **S** 或 **C** 保存，**D** 丢弃。待程序重新就绪后再开始下一轮 |
| 退出或急停 | 连按两次 **Q** 保存并退出，**Esc** 请求急停 |

默认按 16 Hz 更新臂手目标，每轮最多录制 60 秒。`--max-duration` 调整录制时限。`--no-record` 关闭相机和录制，取消录制时限，**仍会控制真机**。

保存后在 `episodes/pick_apple/episode_*` 中查看 [Raw 录制](data.md#raw-录制)。先[离线检查](data.md#检查与真机回放)手指开合、末端移动和抓取时的目标与实测轨迹。

## 从人手运动到臂手目标

[遥操作循环](../dexmani_real/experiments/teleop.py)在开始跟随时，用当前腕姿和实测末端位姿建立映射。

1. **腕姿映射**　[腕部控制器](../dexmani_real/teleop/vr.py)将相对位移和旋转变换到基座系。位移按 `teleop.vr_pos_scale` 缩放并限制在工作空间内。平滑后的末端位姿经[逆运动学](../dexmani_real/control/ik.py)得到 7 个臂关节目标。
2. **手形重定向**　将人手关键点转换到[掌坐标系](../dexmani_real/retargeting/landmarks.py)，分离手形与腕部运动。[求解器](../dexmani_real/retargeting/solver.py)采用 [DexPilot](https://arxiv.org/abs/1910.03135) 的变体，在关节角度和速度约束下用 SLSQP 拟合指尖间向量、掌到指尖的向量及指节方向。捏合时按指尖距离调整各指对的权重。
3. **目标提交**　臂手目标[完整提交](data.md#raw-录制)后才更新求解参考。Raw 保留滤波前的人手关键点，便于对照原始手势与机器人响应。

[关键点滤波](../dexmani_real/config/teleop.py)默认关闭。要启用 One Euro 滤波，可在实验配置中将 `hand_retargeting.landmark_filter` 设为 `"one_euro"`。

## 暂停与恢复

腕姿跳变或手部反馈短暂中断时，程序暂停跟随。保持右手可见，等待机械臂停稳、反馈恢复和腕姿稳定。恢复后以实测姿态重新建立映射，录制另起一个连续段。VR 断连会结束本轮，重连后需重新按 **B**。

在策略运行中接手已有抓握时，使用 [DAgger 人工纠正](dagger.md)。接管后按手形的相对变化控制 XHand。
