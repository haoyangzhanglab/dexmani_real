# 实验数据

## Raw 记录什么

每个已发布的 `episode_*` 目录包含 `data.h5` 和按控制时间写入的 `rgb.mp4`。一次录制可包含多个连续段。Raw 分别保存传感器观测、实测关节状态和已提交的关节目标。元数据 `collection_source` 表明本次录制的来源。离线标注生成同目录的 `hoi.h5`，通过原始相机帧序号、时间和外参与 Raw 对齐。

| 来源 | 记录内容 |
| --- | --- |
| `teleop` | 遥操作完整提交的臂手目标及对应观测，含 VR 输入。在有效期内重新提交上一目标也会记录。 |
| `policy_rollout` | 使用 `--record-raw` 时，每个连续段从首次完整提交臂手目标的观测开始记录。段内没有新提交的行，动作字段为 NaN。 |
| `dagger_intervention` | 仅记录人工控制时完整提交的臂手目标及对应观测，含 VR 输入。整轮没有专家动作时不保留 Raw。 |

策略模型与 Raw 共享该次关节采样。模型使用派生点云或 HOI 时，Raw 独立读取相机的最新 RGB-D，两条路径可能使用不同来源帧。Raw 的来源时间和序号可用于分析记录帧的时效，不能逐字节复现每次模型输入。

**动作时间与语义。** `timing/rows` 的两个动作时间均使用主机单调时钟，单位为 ns。

| 时间字段 | 对应元数据 | 记录事件 |
| --- | --- | --- |
| `action_arm_publish_ns` | `arm_action_semantics=q_goal_mailbox_published` | xArm 目标成功发布到邮箱。新目标可覆盖尚未被伺服线程消费的目标。 |
| `action_hand_sdk_reply_ns` | `hand_action_semantics=q_goal_sdk_write_acknowledged` | XHand 最后一次成功 SDK 写入的回执。实际关节位置见反馈字段。 |

完整提交行满足 `observation_ns <= action_arm_publish_ns <= action_hand_sdk_reply_ns`。段内无新提交时，两个动作时间均为零，两组目标均为 NaN。重发目标使用本次提交时间。导出 `action` 或 `action_ee` 时，Zarr 根属性保留两个设备的动作语义，并以 `action_semantics=held_accepted_joint_target` 标记段内保持规则。

启用 Raw 录制时，`episode_*.submission-failures.json` 保存本次录制的提交异常。`attempt_ns` 标识本次尝试，`outcome` 描述两个设备上已知的提交结果，`failure_stage` 记录抛出异常的阶段。若臂目标已发布且手部 SDK 已确认，随后停止检查仍可中止本拍。这种情形会留下完整提交的故障记录，Raw 不接纳该动作行。

使用 `scripts/visualize_episode.py` 查看 Raw 时，动作曲线分别按邮箱发布时间和 SDK 回执时间绘制，时间零点取首行观测时刻。横轴切换到 `step` 可查看动作对应的原始行号。段内无提交的行只显示观测。

**VR 时间与序号。** `vr_sequence_id` 标识主机发布的一条组合观测。`vr_wrist_sequence_id` 和 `vr_landmarks_sequence_id` 分别标识其中的右腕包和关键点包。两路独立更新，复用一个包时沿用其序号和接收时刻。接收时间来自主机单调时钟，`vr_recv_ts_ns` 取两路中的较早值。头显的光学采样时刻未知。

## 导出训练数据

将一个 Raw episode 或直接包含 `episode_*` 的目录传给导出脚本，输出路径须为新路径。Raw 用 `timing/segment_starts` 标记连续段。每段导出为独立的 Zarr 轨迹，训练取样应遵守段边界。

```bash
python scripts/export_zarr.py episodes/my_task \
  --fields action joint_state --output datasets/my_task.zarr
```

省略 `--fields` 时默认导出全部支持字段。如果任一选中的 Raw 缺少 `hoi.h5`，默认字段仅排除 `object_pointcloud`。显式指定 `--fields` 时，所有选中的 Raw 都按指定字段校验。导出物体点云前需完成 [HOI 标注](object_reconstruction.md)。

`joint_state` 来自实测关节反馈。导出 `action` 或 `action_ee` 时，每个采集段的首行都须有完整提交的臂手目标，段内无新提交时沿用本段最近的目标。仅导出观测时无需动作标签。每帧选中的点云须包含有限值，且至少有一个点的 XYZ 向量非零。

导出场景点云 `point_cloud` 时，每条 Raw 按 `timing/rows` 中的 `camera_sequence` 识别相机帧。首次遇到一个序号时，用该行的深度和解码 RGB 计算点云。后续引用同一帧的行复用该点云，跨处理批次和采集段也一样。每个控制行仍写入一行所选字段，RGB 和深度按行读取。每条成功导出点云的 Raw 会记录控制行数、处理帧数、复用行数和复用比例。

Zarr 根属性 `data_processing` 记录所选点云的处理参数。场景点云的 `xyz_unit` 为 `m`；物体点云记录固定模板点数，与实测关节特征一并导出时还记录 `joint_state_source=raw_observation_row`。

任一选中字段在任一行不合格，整条源 Raw 都会被拒绝，包括已经处理的块。成功输出的 `meta/episode_ends` 仅反映获接纳 Raw 原有的采集断段，`rejected_episodes` 记录被拒绝的来源和原因。所有 Raw 均被拒绝时导出失败。

## 真机回放

`scripts/replay_episode.py` 按标称频率重发所选 Raw 段的关节目标。多段录制必须用 `--segment` 指定段号（从 0 开始），且段内每一行都须有完整、有限的臂手目标。回放时按 **S** 或 **Q** 停止退出，按 **Esc** 急停。

## 时序分析

VR 遥操作、键盘点动和回放均可用 `--timing-output trace.json` 保存事件。文件顶层包含 `metadata`、`control`、`servo`、`feedback` 和 `hand_feedback`。事件使用主机单调时钟，各缓冲区的 `dropped` 是未保留的样本数。统计在退出设备控制后按需计算。

```bash
python -m dexmani_real.runtime.timing_analysis trace.json
```

- `control_period_ms` 来自同一轮相邻控制采样或回放行的起始时间差，跳槽会拉长该间隔。
- `command_submit_ms` 从调用提交边界计至返回或异常，包含在校验阶段即被拒绝的命令。按实际邮箱发布时间连接首个伺服调用，可分别查看发布到伺服的延迟、SDK 调用耗时和实测关节跟踪误差。部分提交仍可留下机械臂发布记录。
- `hand_feedback` 的成功样本表示本次读到了有效关节反馈。`hand_send` 的成功样本表示在期限内获得 SDK 确认。读写耗时按 owner 操作的起止时刻统计，包含同一次操作内的 CRC 重试。缺少回执的写入计入失败次数，耗时留空。反馈来源时间取实际查询起点，各指触觉保留各自最近有效样本的时间。
