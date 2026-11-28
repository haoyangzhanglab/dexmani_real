# 实验数据

## Raw Episode

VR 遥操作和策略运行共用录制链路。Raw Episode 保存实测关节、触觉、原始 RGB-D、动作目标和各观测的来源时间，可附加按行对齐的手物交互（HOI）标注。[物体重建与 HOI](object_reconstruction.md#跟踪与逐行快照)

相机首帧就绪后，会话保存相机序列号、内参、深度尺度和已加载的外参。每个试次启动录制时，将这份快照与当时的触觉校准参数一同写入 Raw。XHand CRC 计数记录从该次录制启动到首次请求收尾之间的增量。

接纳 `B` 后至首次录制收尾请求前，按 `D` 会请求停止并登记丢弃。首次收尾请求固定本段的处置与截止时间。等待录制线程收尾时按 Ctrl+C 会立即请求急停，随后按原处置和原期限继续收尾。要保存的录制会处理队列中已接纳的帧。遥操作退出时，即使此前的有效帧已成功发布，已知会话故障或急停仍使用 emergency 提示。音频选择和 Raw 发布结果各自反映对应的事实。

关闭录制的试次也在首次收尾时冻结 D。段间轮询调用 `finish(wait=False)` 时会跳过 writer 等待，Sidecar 写入、目录发布和删除仍由主线程同步完成。

录制线程写入 `.tmp_episode_*`，完成文件关闭和队列清理后发出完成信号。主线程收到信号并确认录制成功后，将保存的录制发布到正式目录。写入和读取都要求最终结束原因是非空字符串，暂存标记 `recording_incomplete` 不能用于发布。录制失败会停止运动并结束会话，诊断保留原始异常和尚存的暂存目录。

超过 60 秒收尾期限后，录制标记为失败并保留暂存目录。确认设备和运行资源关闭、尝试输出诊断后，两条命令行入口可在后台任务超时且仍未完成时直接以状态 `1` 退出。设备关闭未获确认时，解释器继续等待后台线程。

观测质量被拒绝或录制队列满时，本段截断，保存此前有效数据并标注原因。丢弃本段或成功收尾的空段会移除暂存目录。

## 提交失败记录

Teleop 与 Policy 通过 `Robot.send_action(..., on_failure=...)` 将当前试次关联到本次调用。提交失败时，Robot 先记录设备事实，再把本次事件交给调用方，随后传播原异常。收尾时，Recorder 将失败事件原子写入与 Raw 目录同级的 `<episode-name>.submission-failures.json`。例如，从策略会话目录运行：

```bash
python -m json.tool episode_001.submission-failures.json
```

文件中的 `episode` 和 `collection_source` 标识归属。每条事件的 `attempt_sequence` 在同一个 Robot 实例内递增。请求目标使用 rad，两个 `*_joint_names` 数组给出各轴顺序；`arm_hold` 表示臂保持请求。被拒的非法输入保留原形状，非有限数值在 JSON 中用字符串表示。所有 `*_ns` 均使用主机单调时钟。原始命令截止时刻是 `expires_ns`，手部的有效期限 `hand_deadline_ns` 还受实测反馈新鲜度约束。

| 设备 | 字段含义 |
|---|---|
| Arm | `not_requested` 表示未请求臂，`not_submitted` 表示发布前已拒绝，`published_to_mailbox` 表示主机取得邮箱发布时间。异步中断落在邮箱调用中且未取得返回值时，状态和时间均为 `null`。 |
| Hand | `not_requested` 表示未请求手，`not_attempted` 表示流程在更早阶段退出，`rejected_before_write` 表示手部校验或发送准备在首次写入前拒绝。已调用 SDK 且缺少按期有效回执时为 `write_attempted_unconfirmed`。成功或过流告警回执通过原期限检查后为 `sdk_reply_received`。 |
| SDK 写入 | `hand_writes` 按调用顺序保存每次尝试，包含 CRC 重试。空数组表示未尝试写入。每项的 `reply_ns` 是主机观察到 SDK 返回的时间，`return_code` 是可取得的 SDK 码。SDK 抛错时该次可无返回时间、无返回码。主机还会在返回码处理后检查有效截止时间；因此回执时间早于期限的写入也可能记录为确认超时。迟到的零码仍保留。 |

`complete_submission` 要求全部所请求的设备达到对应提交边界并通过最终运行检查。失败时，只要交付仍有疑问就记为 `submission_unknown`；已知有提交副作用但整次调用失败时记为 `partial_submission`，包括手已及时回复、最终健康检查失败的情况。双方均未提交的失败记为 `rejected_before_any_submission`。事件同时给出 `failure_stage`、`exception_type` 和 `message`。

成功提交只更新 Robot 当前记录；完整臂手目标沿原 Raw Action 路径写入。训练导出与回放读取原有 HDF5 字段。实测关节值及来源时间来自反馈通道，判断实际位置或停稳仍需测量。

即使首条命令即失败、主动丢弃 Raw、writer 超时或 Raw 发布失败，收尾仍尝试保存诊断文件。可从 Recorder 结果的 `submission_failure_path` 定位。写入失败时，`submission_persistence_error` 单独报告路径及错误，结果中保留 `submission_failures`。控制 tick 仅在内存中登记；进程在首次收尾前被强制终止可能丢失记录。

当前 Recorder 的 XHand 计数中，`unconfirmed_writes` 按位置指令计数：至少尝试一次 SDK 写入且未完成确认即加一。同一指令的 CRC 重试各自计入 `write_errors`，写入前拒绝不计入这两项。此前版本的 `unconfirmed_writes` 仅覆盖最后保留 CRC 码的失败。

## 时间与动作

相机、机械臂和灵巧手独立采样。控制循环按观测行组合快照，各模态保留自己的来源时间。暂停或采样中断会划分连续段。

动作记录保存主机完整提交的臂手绝对目标。臂发布时间取自邮箱，手部确认来自及时有效的 SDK 回执，机器人实际运动由关节反馈描述。VR 录制成功提交的行。策略正常等待时可记录没有新目标的观测行。真机回放直接使用所选连续段的原始目标，要求该段每行都有完整目标。可选时序文件的 `arm_publish` 记录邮箱发布事实。点动、遥操作的 `arm_submit` 和回放的 `replay_row` 分别保存本次调用的发布时间与整次提交标志 `accepted`。汇总仅使用该行实际记录的发布时间。

### LeRobotDataset 离线对照

每个 Raw 试次独立发布，可包含多个连续段。采集后可单独更新该试次的 `hoi.h5`。离线对照的 LeRobot 0.7.0 使用默认 Parquet 写入流程，独立读者在 `finalize()` 后可打开数据集，新增 HOI 列会生成新的数据集分片。

与 LeRobotDataset 对照时，实测时间需单独保留，标准 `timestamp` 由帧号与 FPS 生成。要重现点云，应无损保存原始深度计数并使用该相机记录的 `depth_scale`。要精确重现回放目标，可用 `dataset.select_columns(...).with_format("arrow")` 读取原始 `float64` 动作列，默认逐帧张量读取会转为 `float32`。

## 图像与模型输入

下表给出单行数组。在线历史与 Zarr 在最前面增加时间轴。除 RGB 和 depth 外，输出均为 float32。关节 FK 直接使用 float64 实测值或目标值。

| 字段 | 每行 shape | 来源、顺序和单位 | 入口 |
|---|---|---|---|
| `joint_state` | [19] | 实测 xArm J1–J7 后接 XHand SDK 12 轴，rad | 在线、导出 |
| `eef_pose` | [9] | 实测臂 FK，基座系 custom_eef_link 的 XYZ（米）、旋转矩阵第一列、第二列 | 在线、导出 |
| `fingertip_xyz` | [5,3] | 实测臂手 FK，含手基座安装变换，依拇、食、中、无名、小指排列，基座系米 | 在线、导出 |
| `hand_pointcloud` | [N_hand,3] | 各 link 的局部模板经实测 FK 变换；保留分段与点序，基座系米 | 在线、导出 |
| `finger_tactile_force` | [5,3] | 五指 SDK calc_force，fx/fy/fz，反馈缓存已除以 255 | 在线、导出 |
| `taxel_tactile_force` | [5,120,3] | 同一指序，每指按 SDK raw_force 的 taxel 顺序，fx/fy/fz，同一尺度 | 在线、导出 |
| `rgb` | [H,W,3] uint8 | 彩色相机 RGB，固定 K 的针孔网格，线性插值 | 在线、导出 |
| `depth` | [H,W] uint16 | 对齐彩色相机的深度计数，最近邻映射至针孔网格；每计数对应米数见 depth_scale_m_per_unit | 导出 |
| `camera_intrinsic` | [9] | 针孔 K 按行展开，焦距与主点为像素 | 在线、导出 |
| `camera_extrinsic` | [12] | 记录的 color optical→base 刚体变换取逆，base→color optical 的 3×4 按行展开，平移为米 | 在线、导出 |
| `point_cloud` | [N_scene,6] | 同一原始畸变网格的对齐 RGB-D，深度计数乘一次尺度，基座系 XYZ 米及 RGB [0,1] | 在线场景云 worker、导出 |
| `object_pointcloud` | [1024,3] | 模板按物体姿态变换，基座系 XYZ 米，保留物体分段及点序 | 在线有效跟踪结果、离线逐行 HOI |
| `action` | [19] | 最近完整提交的分段保持臂手目标，顺序同 joint_state，rad | 训练标签 |
| `action_ee` | [21] | 保持目标的臂 FK（同 eef_pose 编码）后接 12 个手关节目标，rad | 训练标签 |

触觉读取可应用已验证的无接触偏置。反馈缓存为两种通道分别保存逐指来源时刻，录制行保存各通道最早指时刻。过期指失效，所需触觉须五指均有效；SDK / 255 仅表示设备数值尺度。关节、触觉和点云在导出时要求所选浮点字段有限，场景云为空或 HOI 存在无效行会拒绝整条示教。在线 worker 仅发布有效派生结果，最近一次发布的使用期限由原始来源时刻决定。

### 真实文件对照

`tests/test_feature_roundtrip.py` 写入五行、两个连续段的 Raw，实际编码和解码视频，再导出 Zarr。非单位外参、非零畸变和 0.00025 m/count 深度尺度下，以解码后的 RGB-D 运行在线特征计算，全部共同字段与 Zarr 逐元素相等。安装版策略在关闭训练增强的 CPU 对照中，从同一文件读取的训练样本与部署预处理的字段相等。

可视化回放与导出使用相同的 RGB 线性映射与深度最近邻映射。两者均从原始配对的 RGB-D 计算场景点云。

以下为固定随机种子 42、64×48 合成图像的一次实测。比较前后两条路径仅替换 RGB 为 libx264 / yuv444p / CRF 18 往返后的像素。数值随画面内容及编解码实现变化。

| 编码影响 | 平均绝对误差 | 最大绝对误差 |
|---|---:|---:|
| 原始网格 RGB，0–255 | 5.05820 | 33 |
| 针孔网格 RGB，0–255 | 3.19703 | 30 |
| 场景云 XYZ，米 | 0 | 0 |
| 场景云 RGB，0–1 | 0.0153370 | 0.0823529 |

## 按需导出

训练数据按所需模态导出为 Canonical Zarr，所选模态须通过有效性检查。每个连续段成为独立训练轨迹，并保留与原始录制及行范围的对应关系。手部几何由实测关节经正运动学得到，并与同一观测行的 HOI 物体点云配对。

导出动作时，等待行沿用本段上一次已提交的目标。首次提交前使用本段首行的实测关节状态。关节动作与末端动作来自同一目标序列，后者通过正运动学转换机械臂目标并保留手关节目标。

默认导出全部 Raw 派生字段。所有选中 episode 都有 `hoi.h5` 时，还会导出物体点云。所选模态任一行无效时，整条示教被拒绝，其余示教继续处理。使用 `--fields` 可以按策略选择字段。以下以 `pnp_apple_banana` 为例。

```bash
# RGB 策略
python scripts/export_zarr.py episodes/pnp_apple_banana --output datasets/pnp_apple_banana_rgb.zarr \
  --fields rgb joint_state action
# 场景点云策略
python scripts/export_zarr.py episodes/pnp_apple_banana --output datasets/pnp_apple_banana_pc.zarr \
  --fields point_cloud joint_state action
# 当前 interaction_flow
python scripts/export_zarr.py episodes/pnp_apple_banana --output datasets/pnp_apple_banana_interaction.zarr \
  --fields point_cloud rgb camera_intrinsic camera_extrinsic joint_state \
  eef_pose fingertip_xyz finger_tactile_force action
# CordViP baseline，先完成 HOI 标注
python scripts/export_zarr.py episodes/pnp_apple_banana --output datasets/pnp_apple_banana_hoi.zarr \
  --fields hand_pointcloud object_pointcloud joint_state action
```

省略 `--output` 时，任务目录名决定 `datasets/<任务目录名>.zarr`。直接传入一个 episode 时使用传入路径的父目录名，符号链接可用于组织实验目录。训练数据中的任务名取自 Raw 的 `task_label`。

以上使用绝对关节目标 `action`。使用末端动作的训练配置应选择 `action_ee`。预处理有调整时导出到新目录，保留旧实验数据。部署时应核对训练记录与现场处理参数。
