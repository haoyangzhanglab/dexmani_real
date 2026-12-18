# VR 示教与手部重定向

右腕的相对运动控制 xArm7 末端，右手的 21 个关键点控制 XHand 的 12 个关节。两路映射独立求解，最终联合提交。普通示教和 [DAgger 接管](dagger.md#接管与交还)共用这套映射。

## 采集示教

### 对齐 VR 朝向

先完成[真机准备](../README.md#标定与真机准备)。在 Hand Tracking Streamer 中开启头部追踪，面向机器人基座 +X，按提示保持朝向稳定。

```bash
python scripts/calibrate_vr_heading.py
```

也可加 `--ref wrist`，伸直右臂指向基座 +X。改变站立朝向或重置 VR 坐标系后，重新核对方向。

### 录制一轮

开启右腕和右手关键点追踪。默认录制需要 RealSense。训练场景或物体点云策略时，采集前就要核对相机外参。

**启动时 XHand 会自动回位，请先清空手指活动范围。** 加 `--no-record` 可关闭相机、录制和录制时限，仍会驱动真机。仅控制机械臂时需在配置中关闭 `hand.enabled`，并加 `--no-record`。

```bash
python scripts/collect_teleop.py pick_apple
```

| 阶段 | 操作 |
| --- | --- |
| 待命 | **H** 先让手回位，再让机械臂回位。五指无接触时可按 **T** 校准触觉 |
| 开始 | 右手保持可见，摆好初始手形，按 **B**。等开始跟随后再动作 |
| 离合换位 | 按**空格**，确认停稳再移手。保持腕姿和手形稳定，按 **V** 对齐恢复 |
| 结束本轮 | **S** 或 **C** 保存，**D** 丢弃。重新就绪后可按 **B** 继续 |
| 退出 | **Q** 保存退出，**Esc** 请求软件急停 |

默认控制频率为 16 Hz，每轮最多录制 60 秒，可用 `--max-duration` 修改。先[检查首份 Raw](data.md#检查与真机回放)，对照目标与实测轨迹、指尖开合和接触时刻，再批量录制。

## 从人手运动到臂手目标

[跟踪模块](../dexmani_real/teleop/tracker.py)按接收时间配对腕姿和关键点。启用 XHand 时，两路都要更新，接收时差默认不超过 50 ms，且手形几何有效。只有一路更新时会等待另一份输入。纯臂模式只用腕姿。

**腕部映射。** [腕姿控制器](../dexmani_real/teleop/wrist.py)用起始腕姿和实测末端位姿建立相对关系，将后续位移和转动转换到基座系。默认人手平移 10 cm 对应 7 cm 的末端请求。控制器限制工作空间，小幅运动加强平滑，大幅运动加快跟随，再由 [Pink 逆运动学](../README.md#xarm7-末端跟随)求解臂关节角。

### XHand 手形映射

[手形提取](../dexmani_real/teleop/retargeting/landmarks.py)以腕根为原点，用中指根和掌宽方向建立掌坐标系。整只手平移或转腕时，相同的手形仍产生相同的掌系输入。

| 场景 | 映射方式 | 操作含义 |
| --- | --- | --- |
| 普通示教开始 | 绝对手形 | 四根长指按人手屈伸、食指外展和机器人连杆长度重建，拇指按运动链长度缩放。开始前先摆好希望机器人跟随的手形 |
| 暂停后重新对齐、DAgger 接管 | 相对手形 | 首拍保持实测抓握，随后跟随相对起点的关节角、末节方向、拇指位置和开度变化。接手时无需复刻机器人的抓握 |

普通示教一旦重新对齐，本轮余下时间使用相对手形。下一轮重新从绝对手形开始。

[手部求解器](../dexmani_real/teleop/retargeting/solver.py)用 Pinocchio 计算指尖位姿和雅可比，用 NLopt SLSQP 求解关节目标。主要考虑三类运动。

- **自由运动**同时匹配腕根到指尖的向量、末节方向和关节姿态。相邻解之间的正则项抑制突变。
- **对捏**随拇指靠近长指，逐渐提高三维对指向量的权重。各长指共用一个拇指目标，开度和方向分别处理。绝对映射的最小目标间距为 8 mm，接管时允许保留更小的已有开度。
- **连续跟随**按每根手指的运动和对捏开度变化调整低通滤波，再逐指等比限速，默认上限为 4 rad/s。[跨指检查](../dexmani_real/control/collision.py)沿目标之间的路径采样，发现网格相交时缩步，尽量保留其他手指的运动。

求解默认在操作限位内留出 1° 余量。自定义限位时，扣除余量后每个关节都要有活动范围，食指侧摆要保留向外展开的空间。

起点已在余量区时允许保持或向内退回，允许范围随已提交位置逐步收紧。食指已内收时也可原位接管，退回中立位后不再主动内收。

**8 mm 指两个指尖坐标原点之间的目标距离。** 实际指腹间隙和抓握力仍需单独核实。离散网格检查可能漏检，也不覆盖物体接触。

### 手部实验配置

在[重定向配置](../dexmani_real/configs/teleop.py)中一次改变一组参数，保留相同的控制频率、设备限位和任务条件。下例关闭末节方向损失，保存为 `experiment.py` 后给采集或 DAgger 命令加 `--config experiment.py`。

```python
from dexmani_real.configs.real import RealConfig
from dexmani_real.configs.teleop import HandRetargetingConfig

CONFIG = RealConfig(hand_retargeting=HandRetargetingConfig(direction_weight=0))
```

| 实验 | 参数设置 | 保留的行为 |
| --- | --- | --- |
| 去掉末节方向损失 | `direction_weight=0` | 指尖位置和屈伸姿态仍参与求解 |
| 关闭对捏映射 | `pinch_weight=0` | 保留自由手形跟随，关闭对捏目标、权重切换和对捏滤波增益 |
| 固定滤波频率 | `motion_boost_hz=0, pinch_boost_hz=0` | 各指共用 `low_pass_cutoff_hz`，默认 0.4 Hz |

从 Raw 的 `effective_parameters` 核对本次配置、求解参数和模型版本。对照实验可分别观察静止抖动、开合响应、接触时刻和任务成功率。

**方法参考**包括 [DexRoam 的腕尖映射](https://github.com/zhourui9813/DexRoam/blob/e539387a847ac3f70285bfd9ceb35cfff98db614/human_robot_alignment/configs/xhand_right.yml)、[VR-Dex-Retargeting](https://github.com/wengmister/vr-dex-retargeting)、[LeFranX](https://github.com/wengmister/LeFranX)、[AnyDexRT](https://chenxi-wang.github.io/projects/anydexrt/) 和 [Analyzing Key Objectives in Human-to-Robot Retargeting for Dexterous Manipulation](https://arxiv.org/html/2506.09384v2)。

## 暂停与恢复

按**空格**请求臂制动和手部位置保持。松开空格不会恢复运动。**位置保持不能保证抓握力，移手前先检查物体是否稳定。**

按 **V** 后，保持右手可见、腕姿和手形稳定。[恢复流程](../dexmani_real/teleop/recovery.py)用新的 VR 样本确认输入稳定，用实测反馈确认设备停稳，再检查操作限位和跨指相交。看到恢复提示后再动作。

| 普通示教中出现的情况 | 应对方式 |
| --- | --- |
| 短暂等包或手形无效 | 等包时只记录观测。无效手形会断段，不能延长上次有效目标的期限 |
| 手部反馈短暂中断 | 若 VR 持续有效，系统确认保持和停稳后可自动重新对齐。已人工暂停时仍需按 **V** |
| 手形拒解或末端无法继续接近目标 | 旧目标仍有足够有效时间时可以重发，时间不足则暂停 |
| 腕姿跳变、目标过度超前或出现跟踪暂停提示 | 检查 VR 追踪、设备跟随和现场，确认恢复后按 **V** |
| VR 断连、保持过流或关节跟踪偏差已超限 | 本轮结束，核查设备与现场后再开始 |

发现方向或开合异常时立即停止本轮。离合用于换位，不能替代急停。
