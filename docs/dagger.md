# DAgger 人工干预采集

用 `scripts/run_policy_with_dagger.py` 让策略执行任务。当策略进入需要纠正的状态时，操作者按 **V** 用 VR 接管，完成纠正后再按 **V** 交还策略。一轮内可以多次接管。每一拍只有一个控制方，策略和人工命令都由同一个 Rollout 控制线程提交。此入口负责采集，后续训练沿用现有 Zarr 数据流程。

## 启动会话

准备策略 Checkpoint、xArm7、启用的 XHand、RGB-D 相机和能持续跟踪右腕与手指关键点的 VR 设备。在仓库根目录运行。要先离线查看配置，可运行 `python scripts/run_policy_with_dagger.py --print-config`；该命令会在连接硬件和启动 VR 前退出。

```bash
python scripts/run_policy_with_dagger.py /path/to/checkpoints/latest.pt \
  --num-episodes 20 \
  --max-duration none \
  --output rollouts/my_task
```

实验有自己的配置或朝向标定时，可分别传入 `--config /path/to/real.py` 和 `--vr-transform /path/to/vr_transform.json`。省略后者时使用仓库的 `VR_TRANSFORM_PATH`。启动后按提示让右手清晰可见，完成手部骨长标定。人工控制频率取策略实际执行频率 `1 / execution.control_dt_s`。启动过程会检查该频率与命令租约、XHand 目标更新速率是否相容。

## 操作一轮

| 阶段 | 操作 | 系统行为 |
| --- | --- | --- |
| 策略执行（`POLICY`） | 按 **B** 开始一轮，在需要纠正时按 **V** | 清空策略观测历史、待执行动作、在途查询记录和 IK 参考，立即请求机械臂保持。XHand 维持上次确认的抓握目标。 |
| 等待接管（`TAKEOVER_PENDING`） | 让右手保持可见，待日志显示“人工控制已接管”后开始纠正 | 等待机械臂停稳、保持请求后的新臂手反馈、XHand 确认，以及当前 VR 连接上的新腕姿和稳定手形，再建立锚点。 |
| 人工控制（`EXPERT`） | 移动右腕和手指完成纠正，再按 **V** | 提交完整臂手目标后写入专家样本。交还时结束当前连续段，清除锚点并请求保持。 |
| 等待交还（`RETURN_PENDING`） | 等待策略重新执行 | 回收在途推理。旧查询已清除，迟到结果会被丢弃。收到保持后的新臂手反馈后，以最新观测和 `reset_episode=True` 重新推理，保持到首条新策略命令提交成功。 |

接管或交还的等待期间会忽略重复的 **V**。**S** 或 **C** 停止并保存本轮，**D** 丢弃本轮全部干预，**Q** 正常退出，**Esc** 紧急停止。这些按键优先于同批次的 **V**。纠正效果由操作者判断，保存和丢弃以整轮为单位。

### 接管瞬间的手形

操作者可以从自然手形接管，即使机器人正握着物体。腕部以接管时的实测末端位姿和 VR 腕姿为起点。手指使用同一时刻的实测 XHand 关节 `q_robot_0` 和现有重定向器求出的手形 `q_retarget_0`。之后每拍的执行目标为：

```text
q_target = clip(q_robot_0 + (q_retarget - q_retarget_0), q_min, q_max)
```

因此，手形相对接管时的变化为零时，目标仍是原来的实测抓握关节。臂手命令提交成功后，求解器以本拍的绝对解 `q_retarget` 更新内部参考。若 VR 过期、断连或腕姿跳变，系统中断当前段并请求保持；恢复有效跟踪后，从当时的实测姿态重新锚定。若专家命令租约已到期，则结束本轮，结束原因是 `target_expired`。[手部重定向细节](hand_retargeting.md)

## 找到并导出干预样本

启动日志打印实际的 `session_*` 目录。目录中的 `run_config.yaml` 保存运行配置，`session_result.json` 记录各轮结束原因和录制结果。每轮至多发布一份 Raw，来源为 `dagger_intervention`。整轮没有专家帧时，录制器会删除空录制。

每行对应一次成功提交的完整专家臂手目标，连同当拍的 RGB-D、实测臂手关节、触觉、VR 腕姿、手部关键点和时间戳一起保存。动作标签表示已提交目标，实际运动可通过反馈检查。策略执行、等待和部分提交均不写专家行。交还、漏拍或跟踪中断会分段，后续首条有效提交的位置写入 `timing/segment_starts`。

将下例的输入替换为日志打印的、直接包含 `episode_*` 的会话目录。示例导出关节目标和关节观测；实际训练应选取与任务一致的观测字段、动作空间、控制频率和预处理。

```bash
python scripts/export_zarr.py /path/to/session_YYYYMMDD_HHMMSS \
  --fields action joint_state \
  --output datasets/my_task_interventions.zarr
```

导出器把每个连续干预段写为独立的 Zarr 轨迹，现有 `DemonstrationDataset` 和 `SequenceSampler` 按段采样。例如，同轮两次干预各提交两帧，中间的策略执行不产生专家行，Raw 的段起点为 `[0, 2]`。[Raw 字段与导出](data.md)
