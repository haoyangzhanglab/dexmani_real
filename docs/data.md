# 实验数据

Raw 保存一次录制中的观测和已提交目标。Zarr 将 Raw 转成训练所需的字段，并沿用采集时的连续段边界。一条 Raw 可以包含多段，每段独立导出为一条训练轨迹。

## Raw 录制

每个已发布的 `episode_*` 目录至少包含一行数据，文件为 `data.h5` 和 `rgb.mp4`。需要物体点云时，离线标注会另存 `hoi.h5`，并与 Raw 的相机帧对齐。[HOI 标注](object_reconstruction.md#实验流程)

| 录制来源 | 记录内容 |
| --- | --- |
| 遥操作（`teleop`） | 完整提交的臂手目标、对应观测和原始 VR 输入。 |
| 策略评估（`policy_rollout`） | 从每段第一次完整提交起记录观测。段内没有新提交的行，动作字段记为 NaN。 |
| DAgger（`dagger_intervention`） | 人工接管期间完整提交的臂手目标、对应观测和原始 VR 输入。 |

实测关节状态与动作目标分别保存。xArm 的动作时间是目标发布时间，XHand 的动作时间是主机收到 SDK 写入回执的时间，包含已确认但带过流告警的写入。实际到达位置由反馈记录。各设备保留各自的来源时间，Raw 相机帧与策略使用的派生视觉特征可能来自不同帧。

HDF5 保留纳秒时间。RGB 视频以首帧控制时间为零点，将各帧的相对时间四舍五入到微秒，保留段间停顿。相邻帧的时间差须在 1 至 2,147,483,646 微秒之间，约 35 分 47 秒的上限只针对单次间隔。读取 RGB 时要求视频时间基为 `1/1000000`，并逐帧核对控制时间。

若发布目录后收到中断，录制结果仍显示 `status=published` 和实际路径 `path`，收尾异常另记在 `error` 中。批量导出仍会选中该目录，可用 `--exclude episode_001` 按目录名排除。

Raw 保留 RealSense SDK 的畸变模型名称。图像矫正、点云反投影和相机标定支持 `distortion.none` 和 `distortion.brown_conrady`。

## 导出训练数据

输入可以是单条 Raw，也可以是直接包含 `episode_*` 的目录。输出须为新路径。建议显式指定策略所需的字段。

```bash
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state action --output datasets/my_task.zarr
```

- `joint_state` 使用实测关节状态。`action` 和 `action_ee` 来自已提交的臂手目标。每段首行须有完整目标，后续无新提交的行沿用本段最近目标。
- `object_pointcloud` 依赖 `hoi.h5`，`hand_pointcloud` 由实测臂手关节生成。省略 `--fields` 时默认选取全部字段，任一输入缺少 `hoi.h5` 时自动排除 `object_pointcloud`。
- 所选字段的输入损坏或校验失败时，导出会回滚这条 Raw 的所有行，在 `rejected_episodes` 记录原因，并继续处理后续 Raw。特征计算异常、系统 I/O 错误或 Zarr 写入失败会中止整次导出。仅成功完成的导出会发布到目标路径。
- 用 Zarr 的 `meta/episode_ends` 划分训练轨迹。做模态对照实验时，核对各份导出的 `source_episodes` 和 `source_row_ranges`，确保训练轨迹来自同一批 Raw 和相同行区间。仅导出关节等无需视频的字段时不会检查 RGB。
- 导出触觉时，若 Raw 缺少 `effective_parameters.tactile_calibration` 对象或该记录损坏，导出会跳过这条 Raw。只需关节和动作时可用 `--fields joint_state action`，不读取触觉校准记录。
- Zarr 根属性 `source_tactile_calibration` 按 Raw 名称记录最近校准是否成功（`calibrated`）和当前是否扣除偏置（`bias_applied`）。复校失败时旧偏置可能仍生效，单项未知值为 `null`。条件混用会提示并保留数据，做对照时可用 `--exclude` 排除不同条件的示教。触觉值仍按 SDK 读数除以 255。
- 导出物体点云时，每条 Raw 的标注必须与首条成功导出的 Raw 使用同一份模板。导出会核对物体名称、分段和点序。

## 检查与真机回放

```bash
python scripts/visualize_episode.py /path/to/episode
python scripts/replay_episode.py /path/to/episode --segment 0
```

回放按录制的标称频率发送绝对关节目标。多段录制须用从 0 开始的 `--segment` 选段。连接设备前会核对所选段的每一行是否都有完整提交，并报告缺失提交的 Raw 行号或越限关节。开始前，任一臂手关节的实测位置与首行目标相差超过 10° 时，回放会拒绝启动。

每次提交前、行间等待和末行 0.5 秒驻留期间都会检查臂手反馈。任一反馈过期即请求停止，并结束回放。XHand 后台采样遇到不可恢复错误时，手部进程立即拒绝新请求，通知机械臂停止并上报异常。此时不能再按 **H** 回位。

**S** 或 **Q** 停止退出，**Esc** 急停。正常结束或中断时，先请求机械臂停止，随即尝试保持手部位置，再等待臂停稳。保持只使用最近一次写回执之后的实测手姿，必要时限时补读一次。回放完成且确认停稳后，可按 **H** 回位并退出。

回放时加上 `--timing-output trace.json`，可在退出时将目标提交、伺服调用和设备反馈的时序写入新的 JSON 文件。
