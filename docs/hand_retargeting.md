# VR 示教与手部重定向

右腕的相对运动控制 xArm7 末端，右手的 21 个关键点控制 XHand 的 12 个关节。普通示教和 [DAgger 人工接管](dagger.md) 共用这套映射，区别在于开始跟随时如何确定手形基准。

## 采集示教

### 对齐 VR 朝向

先完成[真机准备](../README.md#标定与真机准备)。在 Hand Tracking Streamer 中开启头部追踪，面向机器人基座 +X，按提示保持稳定。

```bash
python scripts/calibrate_vr_heading.py
```

也可加 `--ref wrist`，伸直右臂指向基座 +X。改变站立朝向或重置 VR 坐标系后，重新核对方向。录制时开启右腕和右手关键点追踪。若后续需要场景或物体点云，先确认当前 RealSense 的外参已经标定。

### 录制一轮

**启动时 XHand 会自动回位。** 清空手指活动范围后再运行。

```bash
python scripts/collect_teleop.py pick_apple
```

| 阶段 | 操作 |
| --- | --- |
| 待命 | **H** 先让手回位，再让臂回位。五指无接触时可按 **T** 校准触觉 |
| 开始 | 保持右手可见，摆好初始手形，按 **B**。确认开始跟随后再动作 |
| 换位 | 按**空格**暂停，确认停稳后移手。稳定腕姿和手形，按 **V** 重新对齐 |
| 结束 | **S** 或 **C** 保存，**D** 丢弃。回到待命后可再次按 **B** |
| 退出 | **Q** 保存退出，**Esc** 请求软件急停 |

默认控制频率为 16 Hz，单轮录制上限为 60 秒，可用 `--max-duration` 调整。保存后到 `episodes/pick_apple/` [检查录制](data.md#检查与真机回放)，重点看手指开合、接触时刻和连续段长度。

`--no-record` 关闭相机、录制和录制时限，**仍会驱动真机**。仅控制机械臂时，在配置中禁用 XHand 并加 `--no-record`。

## 从人手运动到臂手目标

[跟踪模块](../dexmani_real/teleop/tracker.py)配对独立到达的腕姿和手部关键点。启用 XHand 时，两路都更新且接收时间足够接近，才能生成新目标。系统以较早的接收时刻判断时效，重复读取同一帧不会延长有效期。

| 路径 | 输入与计算 | 输出 |
| --- | --- | --- |
| [腕部映射](../dexmani_real/teleop/wrist.py) | 以起始腕姿和实测末端位姿为基准，把位移与旋转变换到基座系，再平滑并限制工作范围 | 末端目标，经[逆运动学](../README.md#xarm7-末端跟随)得到臂关节角 |
| [手形提取](../dexmani_real/teleop/retargeting/landmarks.py)与[重定向求解](../dexmani_real/teleop/retargeting/solver.py) | 在掌坐标系中分离转腕与手指屈伸，联合匹配指尖位置、末节方向和关节姿态。拇指靠近其他指尖时加强对捏约束 | 受限速和[跨指碰撞检查](../dexmani_real/control/collision.py)约束的手部关节角 |

[遥操作控制器](../dexmani_real/teleop/teleoperator.py)组合臂手目标，完整提交后才更新跟随参考。等待或重发不会刷新原目标的时效。抓握是否稳定仍需结合实测和现场观察判断。

### XHand 手形映射

- **普通示教首次跟随用绝对手形。** 按当前人手姿态生成目标，按 B 前先摆好希望机器人跟随的手形。
- **重新对齐和 DAgger 接管用相对手形。** 以机器人当前实测抓握为起点，随后跟随人手的开合与姿态变化。接管前无需模仿机器人的抓握。普通示教重新对齐后，本轮余下时间沿用相对映射。

设计参考了 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)、[VR-Dex-Retargeting](https://github.com/wengmister/vr-dex-retargeting) 和[重定向目标对比研究](https://arxiv.org/html/2506.09384v2)。

### 手部实验配置

例如，研究末节方向约束对抓取的影响时，将下例保存为 `experiment.py`，给采集或 DAgger 命令加 `--config experiment.py`。

```python
from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.teleop import HandRetargetingConfig

CONFIG = RealConfig(hand_retargeting=HandRetargetingConfig(direction_weight=0))
```

也可单独设 `pinch_weight=0` 关闭对捏映射。对照时固定[控制周期和其他重定向参数](../dexmani_real/configs/teleop.py)，比较静止抖动、开合响应与抓取成功率。

## 暂停与恢复

**空格用于换位。** 系统请求机械臂制动和手部位置保持，松开空格不会恢复运动。位置保持无法保证抓握力，移手前先确认物体稳定。

| 情况 | 如何继续 |
| --- | --- |
| 短暂等包或手部通信忙 | 系统在目标有效期内等待或跳拍，不追发遗漏动作 |
| 手部反馈短暂中断 | 若 VR 持续有效，系统可在确认保持和停稳后自动重新对齐 |
| 人工离合、腕姿跳变或跟踪暂停 | 检查现场和 VR，稳定右手后按 **V**，等[恢复确认](../dexmani_real/teleop/recovery.py)后再动作 |
| VR 断连、设备反馈过期或跟踪偏差超限 | 本轮结束，核查设备和现场后再开始 |

## 过流与通信异常

示教和策略部署共用 [XHand 控制](../dexmani_real/devices/hand/)与[停止流程](../dexmani_real/devices/robot.py)。读帧出错时，系统保留上次有效样本的原始时间。若臂目标已经发布而手部提交未确认，本轮停止并记录部分提交。

**过流或保持失败后，先确保物体有支撑，检查堵转、关节姿态和设备保护状态。** 正常反馈不会自动解除过流保护。若臂已停稳且通信正常，会话可进入只读待命，此时无法回位或校准。故障排除且反馈稳定后再按 **B**，系统复核停稳并按实测位置确认保持，成功后开始新一轮。

**Esc 请求软件急停。** 已发出的目标仍可能施力。若存在跌落或持续夹持风险，请按现场硬件安全流程处理。
