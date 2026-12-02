# DAgger 人工干预采集

策略执行时，按 **V** 用 VR 接管，完成纠正后再按 **V** 交还。一轮可以多次接管，Raw 只记录完整提交的专家臂手动作及对应观测。

## 启动会话

准备策略检查点、xArm7、已启用的 XHand、RGB-D 相机，以及能跟踪右腕和手指的 VR 设备。在仓库根目录启动会话。

```bash
python scripts/run_policy_with_dagger.py /path/to/checkpoints/latest.pt \
  --num-episodes 20 --max-duration none --output rollouts/my_task
```

启动后按提示保持右手可见，完成手部骨长标定。人工控制沿用策略控制频率。自定义实验配置用 `--config`，VR 朝向标定用 `--vr-transform`。可先运行 `python scripts/run_policy_with_dagger.py --print-config` 离线查看配置。

## 操作一轮

| 按键 | 操作 |
| --- | --- |
| **B** | 开始一轮，由策略控制。 |
| **V**（策略运行中） | 请求接管。保持右手可见，等日志显示“人工控制已接管”后开始纠正。腕部和手指从接管时的实测姿态开始相对控制，可延续当前抓握。 |
| **V**（人工控制中） | 结束当前干预段，交还策略。系统丢弃旧预测，用新观测重建历史并重新推理，首条新命令完整提交后恢复运行。 |
| **S** 或 **C** | 结束并保存本轮。 |
| **D** | 丢弃本轮全部干预。 |
| **Q** | 保存并退出。 |
| **Esc** | 紧急停止并退出。 |

同一批按键中出现 **Esc、Q、D、S、C** 任一键时，优先处理终止命令，跳过 **V** 交接。

**交接期间**，机械臂减速，XHand 按实测指位保持。每次交接保持完成后，系统等待新鲜臂手反馈，并确认机械臂连续停稳 300 ms。首条命令提交前若检测到机械臂再次运动，接管时重新锚定，交还时重新等待停稳并预测。等待期间重复按 **V** 无效。

**VR 跟踪中断时**，系统结束当前连续段并请求保持。重新锚定需要机械臂停稳，并在稳定区间内连续三拍收到新腕包和有变化的手形。静止抓握时若仍持续收到有效 VR 包，即使出现疑似冻结提示，也可继续控制和录制。专家命令超过有效期会结束本轮，结束详情为 `target_expired`。[手部重定向与跟踪](hand_retargeting.md)

**交还后若 HOI 观测丢失或过期**，控制权保持 `POLICY`，常规 Rollout 进入 `HOI_HOLD`。观测恢复、旧推理回收后，策略以 `reset_episode=True` 重新预测，无需再等一次交接停稳。[HOI 观测恢复](policy_deployment.md#hoi-观测恢复)

## 导出干预样本

日志中的 `session_*` 目录包含运行配置 `run_config.yaml` 和各轮结果 `session_result.json`。每轮最多保存一份来源为 `dagger_intervention` 的 Raw，整轮没有专家帧时会删除空录制。

将直接包含 `episode_*` 的会话目录传给导出脚本。以下示例导出关节动作和关节观测。

```bash
python scripts/export_zarr.py /path/to/session_YYYYMMDD_HHMMSS \
  --fields action joint_state --output datasets/my_task_interventions.zarr
```

交还、漏拍或跟踪中断会分段。每个连续干预段导出为独立的 Zarr 轨迹，训练时按段采样。[Raw 字段与分段](data.md)
