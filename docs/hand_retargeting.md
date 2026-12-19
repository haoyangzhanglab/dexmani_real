# VR 示教与手部重定向

右腕的相对运动控制 xArm7 末端，右手的 21 个关键点控制 XHand 的 12 个关节。两路目标分别求解、联合提交。[DAgger](dagger.md) 接管也使用这套映射。

## 采集示教

### 对齐 VR 朝向

完成[真机准备](../README.md#标定与真机准备)后，在 Hand Tracking Streamer 中开启头部追踪，面向机器人基座 +X，按提示保持稳定。

```bash
python scripts/calibrate_vr_heading.py
```

也可加 `--ref wrist`，伸直右臂指向基座 +X。改变站立朝向或重置 VR 坐标系后，重新核对方向。

### 录制一轮

开启右腕和右手关键点追踪，准备好 RealSense。后续若要生成场景或物体点云，采集前先核对相机外参。

**启动时 XHand 会自动回位。** 先清空手指活动范围。加 `--no-record` 会关闭相机、录制和录制时限，仍会驱动真机。仅控制机械臂时，需在配置中禁用 XHand 并加 `--no-record`。

```bash
python scripts/collect_teleop.py pick_apple
```

| 阶段 | 操作 |
| --- | --- |
| 待命 | **H** 先让手回位，再让臂回位。五指无接触时可按 **T** 校准触觉 |
| 开始 | 保持右手可见，摆好初始手形，按 **B**。开始跟随后再动作 |
| 换位 | 按**空格**离合，确认停稳后移手。稳定腕姿和手形，按 **V** 重新对齐 |
| 结束 | **S** 或 **C** 保存本轮，**D** 丢弃。回到待命后可再次按 **B** |
| 退出 | **Q** 保存退出，**Esc** 请求软件急停 |

默认控制频率为 16 Hz，单轮录制上限为 60 秒，可用 `--max-duration` 调整。保存后在 `episodes/pick_apple/` 下[检查录制](data.md#检查与真机回放)，重点看手指开合、接触时刻和连续段长度。

## 从人手运动到臂手目标

[跟踪模块](../dexmani_real/teleop/tracker.py)配对新到的腕姿与关键点。启用 XHand 时，两路输入都有效才生成新的跟随目标。纯臂模式只用腕姿。

- [腕部映射](../dexmani_real/teleop/wrist.py)以初始腕姿和实测末端位姿为基准，把后续位移与转动转换到基座系。经平滑和工作空间限制后，由[逆运动学](../README.md#xarm7-末端跟随)求出臂关节目标。
- [手形提取](../dexmani_real/teleop/retargeting/landmarks.py)将关键点转换到掌坐标系，分离转腕与手指屈伸。[手部求解器](../dexmani_real/teleop/retargeting/solver.py)综合指尖位置、末节方向和关节姿态，拇指接近其他指尖时加强对捏约束。
- [遥操作控制器](../dexmani_real/teleop/teleoperator.py)组合臂手目标。只有提交成功才更新跟随参考。手指运动受限速和[跨指碰撞检查](../dexmani_real/control/collision.py)约束，物体接触与抓握力仍需结合实测判断。

### XHand 手形映射

| 何时建立映射 | 手形基准 | 操作要点 |
| --- | --- | --- |
| 普通示教首次跟随 | 绝对手形 | 按人的当前手形生成目标，开始前先摆好希望机器人跟随的手形 |
| 暂停后重新对齐、DAgger 接管 | 相对手形 | 以机器人的实测抓握为起点，随后跟随人手的开合与姿态变化。无需模仿当前抓握 |

普通示教重新对齐后，本轮余下时间沿用相对映射。下一轮重新从绝对手形开始。

手形映射的设计参考了 [DexRoam](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)、[VR-Dex-Retargeting](https://github.com/wengmister/vr-dex-retargeting) 和[重定向目标对比研究](https://arxiv.org/html/2506.09384v2)。

### 手部实验配置

例如，比较末节方向约束对抓取的影响时，将以下内容保存为 `experiment.py`，给采集或 DAgger 命令加 `--config experiment.py`。

```python
from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.teleop import HandRetargetingConfig

CONFIG = RealConfig(hand_retargeting=HandRetargetingConfig(direction_weight=0))
```

还可单独设置 `pinch_weight=0` 关闭对捏映射，或同时设置 `motion_boost_hz=0, pinch_boost_hz=0` 固定滤波频率。其余参数见[重定向配置](../dexmani_real/configs/teleop.py)。对照时固定控制周期与设备限位，比较静止抖动、开合响应和抓取成功率。

## 暂停与恢复

**离合只用于换位。** 按空格后，系统请求机械臂制动和手部位置保持。松开空格不会恢复运动。位置保持无法保证抓握力，移手前先确认物体稳定。

| 情况 | 如何继续 |
| --- | --- |
| 短暂等包或手部通信忙 | 旧目标仍有足够时间时等待或跳过本拍，不追发遗漏动作 |
| 手部反馈短暂中断 | 若 VR 持续有效，系统可在确认保持和停稳后自动重新对齐。人工暂停仍需按 **V** |
| 腕姿跳变或出现跟踪暂停提示 | 检查现场与 VR，保持右手可见且稳定，按 **V**，等[恢复确认](../dexmani_real/teleop/recovery.py)后再动作 |
| VR 断连、设备反馈过期或跟踪偏差超限 | 本轮结束。核查设备与现场后再开始 |

## 过流与通信异常

示教和策略部署共用 [XHand 控制](../dexmani_real/devices/hand/)与[停止流程](../dexmani_real/devices/robot.py)。

- **读 CRC** 会丢弃坏帧并保留上次有效样本的原始时间。在线跟随遇到单次丢帧时，只要必需信号仍新鲜即可继续。连续丢帧会中断跟随。回位、停稳确认和回放对丢帧更严格。
- **写 CRC** 在时间充足且未取消时，默认重试一次相同的位置目标。若臂目标已发布而手部写入未确认，本轮停止，并记录部分提交。
- **过流**（关节板 `110` 或 SDK `1501035`）会请求机械臂停止，禁止继续写手。正常帧不会自动解除保护。**保持失败**也会阻止继续运动，系统不会反复发送未确认的保持命令。

**过流或保持失败后，先确保物体有支撑，检查堵转、关节姿态和设备保护状态。** 若臂已停稳且通信正常，示教和部署可保留会话，进入只读待命。此时不能回位或校准。故障排除、手部反馈稳定后，重新按 **B**。系统复核停稳并按实测位置确认保持，成功后开始新一轮。若实测明显超出模型限位，系统拒绝保持。

**Esc 请求软件急停**，阻止后续位置写入、重试和退出保持。已发送的目标仍可能施力。若存在跌落或持续夹持风险，请按现场硬件安全流程处理。
