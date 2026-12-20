# VR 示教与手部重定向

右腕的相对运动控制 xArm7 末端，右手的 21 个关键点控制 XHand 的 12 个关节。普通示教与 [DAgger 人工接管](dagger.md)共用这套映射，开始跟随时采用不同的手形基准。

## 采集示教

### 对齐 VR 朝向

完成[真机准备](../README.md#标定与真机准备)后，在 Hand Tracking Streamer 中开启头部追踪，面向机器人基座 +X，按提示保持稳定。

```bash
python scripts/calibrate_vr_heading.py
```

也可加 `--ref wrist`，伸直右臂指向基座 +X。改变站立朝向或重置 VR 坐标系后，重新核对方向。录制时开启右腕和右手关键点追踪。

### 录制一轮

```bash
python scripts/collect_teleop.py pick_apple
```

| 阶段 | 操作 |
| --- | --- |
| 待命 | 确认回位路径畅通，再按 **H** 先让手回位、再让臂回位。五指无接触时可按 **T** 校准触觉 |
| 跟随 | 保持右手可见，摆好初始手形，按 **B**，等开始跟随后再动作 |
| 换位 | 按**空格**暂停，确认停稳后移手。稳定腕姿和手形，按 **V** 重新对齐 |
| 结束 | **S** 或 **C** 保存，**D** 丢弃。回到待命后可再次按 **B** |
| 退出 | **Q** 保存退出，**Esc** 请求软件急停 |

默认以 16 Hz 控制，录制 RGB-D 和臂手信号，每轮最多 60 秒。保存后到 `episodes/pick_apple/` [检查录制](data.md#检查与真机回放)。用 `--max-duration` 调整时长，`--no-record-rgbd` 只录低维信号。**`--no-record` 关闭相机、录制和录制时限，仍会驱动真机。**

## 从人手运动到臂手目标

启用 XHand 时，[跟踪模块](../dexmani_real/teleop/tracker.py)需要同时拿到新腕姿和新关键点，且两路接收时间足够接近。重复读取旧帧不会延长有效期。

- **机械臂**　[腕部映射](../dexmani_real/teleop/wrist.py)以起始腕姿和实测末端位姿为基准，将运动变换到基座系。平滑并约束工作范围后，通过[逆运动学](../README.md#xarm7-末端跟随)求出臂关节角。
- **灵巧手**　[手形提取](../dexmani_real/teleop/retargeting/landmarks.py)在掌坐标系中分离转腕与手指屈伸。[重定向求解器](../dexmani_real/teleop/retargeting/solver.py)匹配指尖位置、末节方向和关节姿态，拇指靠近其他指尖时加强对捏约束，并限制速度、检查跨指碰撞。
- **联合提交**　[遥操作控制器](../dexmani_real/teleop/teleoperator.py)组合臂手目标，完整提交后才更新跟随参考。

### XHand 手形映射

| 开始跟随的时机 | 手形基准 | 操作要点 |
| --- | --- | --- |
| 普通示教首次开始 | 绝对手形 | 按 B 前摆好希望机器人跟随的手形 |
| 暂停后重新对齐、DAgger 接管 | 以机器人实测抓握为起点，跟随人手相对变化 | 无需模仿当前抓握。普通示教重新对齐后，本轮余下时间沿用相对映射 |

做消融实验时，可在[重定向配置](../dexmani_real/configs/teleop.py)中单独设置 `direction_weight=0` 或 `pinch_weight=0`，比较末节方向或对捏约束对抓取的影响。设计参考 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)、[VR-Dex-Retargeting](https://github.com/wengmister/vr-dex-retargeting) 和[重定向目标对比研究](https://arxiv.org/html/2506.09384v2)。

## 暂停与恢复

**空格请求机械臂制动和手部位置保持，松开不会恢复跟随。** 位置保持无法保证抓握力，移手前先确认物体稳定。

- 人工暂停、腕姿跳变或跟踪暂停后，检查现场与 VR，稳定右手并按 **V**，等[恢复确认](../dexmani_real/teleop/recovery.py)后再动作。
- 手部反馈短暂中断且 VR 持续有效时，系统可在确认保持和停稳后**自动恢复**。
- VR 断连、设备反馈过期或跟踪偏差超限会结束本轮。臂目标已发布而手部提交未确认时，系统停止本轮并记录部分提交。

## 过流与通信异常

示教和部署共用[停止流程](../dexmani_real/devices/robot.py)。**过流或保持失败后，先支撑物体，检查堵转、关节姿态和设备保护状态。** 若存在跌落或持续夹持风险，按现场硬件安全流程处理。

臂已停稳且通信正常时，会话可进入只读待命，此时无法回位或校准。正常反馈不会自动解除过流保护。排除故障且反馈稳定后，按 **B** 复核停稳并按实测位置确认保持。回到待命后，再按 **B** 开始新一轮。
