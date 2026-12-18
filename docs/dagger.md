# DAgger 人工纠正

策略先自主执行，操作者在需要纠正时用 VR 接管，再交还策略。**只有人工控制期间完整提交的臂手动作和对应观测写入 Raw。** 每批结束后，人工筛选纠正示范，与基础示教合并训练下一版策略。

## 启动会话

先完成[部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。[DAgger 入口](../scripts/run_policy_with_dagger.py)自动录制，即使策略只用关节状态也需要 RealSense。物体点云策略还需加 `--task-dir` 指定[任务资产](object_reconstruction.md#在线部署)。

**以下命令连接真机。** 请替换为本次实验的可信检查点。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

| 阶段 | 操作 | 控制与录制 |
| --- | --- | --- |
| 自主运行 | 按 **B** 开始 | 策略控制臂手，不写入人工示范 |
| 请求接管 | 按 **V**，右手保持可见，腕姿和手形稳定 | 作废旧预测，保持臂手，等待停稳并建立 VR 映射。等待中再按 **V** 可取消请求并进入交还流程 |
| 人工纠正 | 看到“人工控制已接管”后再动作 | 按策略控制周期跟随腕姿和手形，录制完整提交的动作 |
| 人工离合 | 按**空格**暂停，等停稳再移手。保持腕姿和手形稳定，按 **V** 重新对齐 | 保持臂手，暂停录制，不交还策略。同批收到空格和 **V** 时，人工控制和等待接管期间优先暂停，自主运行期间优先接管 |
| 跟踪暂停 | 看到暂停提示后检查 VR。确认跟踪已经恢复，再按 **V** | 保持期间不跟随。用当前连接的新样本重新检查停稳和手形，恢复后另起一段 |
| 交还策略 | 人工控制时再按 **V** | 结束示范段，停稳后用新观测预测，保持至首条新策略目标提交 |

**接手已有抓握时无需复刻机器人的手形。** [接管模块](../dexmani_real/deploy/dagger.py)通过[腕姿、手形及臂手停稳检查](hand_retargeting.md#暂停与恢复)后，以当前人手和机器人实测抓握为共同起点。随后将[映射后的指尖位移](hand_retargeting.md#xhand-的-dexroam-映射)加到接管时的机器人指尖位置，限速后检查跨指网格相交。

等待接管时，设备停稳与 VR 稳定检查可以同时进行。手部实测超出操作范围、仍在额定范围内时，会显示偏差最大的关节，并额外等待约 300 ms。只有实测恢复后才建立映射。持续越界、超出额定范围或起点手指网格相交会结束本轮。网格检查不覆盖物体接触，也不能测量抓握力。

一轮内可多次接管。物体点云策略在开始本轮前仍需有效的 HOI 观测。进入本轮后，**物体跟踪暂时丢失时可以按 V 接管**。交还策略要等跟踪恢复、旧推理收回和新预测就绪。录制相机、设备与必要进程的故障仍会中止控制。

人工提交要求[腕姿和关键点都更新且求解后仍有足够时间](hand_retargeting.md#从人手运动到臂手目标)。临近到期、腕姿跳变、目标超前过大、`ik_tracking_limit` 或 VR 重连时，程序尝试保持，并等待按 **V** 重新接管。

手部反馈短暂中断或普通求解拒绝（如 `ik_no_progress`）后，只在原连接的 VR 跟踪连续时自动重新锚定。等待臂手停稳期间继续检查腕姿。若腕姿跳变、上次有效配对已过期或连接改变，即使手部已经恢复也需要按 **V**。

已作废的推理超时不会终止接管。若该推理抛出异常，允许继续人工控制，禁止交还故障模型。按 **S** 结束本轮，结果保留异常，按失败轮次处理。正在驱动机器人的策略、设备和录制异常仍立即处理。

双向切换都在求解后再检查停稳和控制权。首步用最后一次确认停稳的臂手实测校验步长。处理按键后、提交人工目标前再核对 VR 连接和手部反馈。若求解期间控制权或连接改变，放弃本拍候选动作，录制中不写入该动作。

**S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。接管和交还计入[单轮时长](policy_deployment.md#评测口径)。

## 核对纠正数据

在 `rollouts/pick_apple/session_*/session_result.json` 中按轮查看以下字段，再[检查录制](data.md#检查与真机回放)。短暂等包产生的 `wait` 行保留观测，不增加 `expert_submissions`。没有完整提交的人工动作时，仍保留评估结果，但不会生成示范目录。

| 问题 | 每轮结果 |
| --- | --- |
| 请求了几次，实际接管了几次 | `takeover_requests`、`expert_entries` |
| 人工提交了多少步，成功交还几次 | `expert_submissions`、`policy_returns` |
| 哪些片段已保存，能否形成训练窗口 | `raw.path`、`raw.segment_lengths`，结合[窗口长度](data.md#读取开环对照窗口)判断 |

请求接管后可能仍在等待，恢复跟随时也可能再次进入人工控制。统计干预次数时要说明使用哪个字段。自主完成与人工辅助完成应分别统计。

## 汇总多轮纠正

保持基础示教的任务名、控制周期和导出字段。保留同目录的 `session_result.json` 供[默认人工监督筛选](data.md#选择动作监督)核实每轮结果。若使用物体点云，先给新录制做[物体标注](object_reconstruction.md#标注与导出)。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_r2.zarr
```

将 `r1`、`r2` 的路径改为直接包含 `episode_*` 的实际会话目录。基础示教保留原 ID，同名纠正录制分别记为 `r1/episode_001` 和 `r2/episode_001`。跨轮沿用同一批次名。排除某份录制可用 `--exclude r1/episode_003`。

### 跨轮固定验证集

追加数据后，只固定随机种子可能改变留出的示教。沿用[基线训练](data.md#共用数据集训练-dp3-和-flowmatch)的 `dataset.val_source_episodes`，让同一份 Raw 的所有连续段始终留在验证集。下面以第二轮 DP3 为例，`val` 应替换为基线留出的来源 ID。

```bash
val=episode_20261209_100000
python -m dexmani_policy.train --config-name=dp3 \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_r2.zarr" action_key=action \
  dataset.val_episodes=0 "dataset.val_source_episodes=[$val]"
```

训练结束后，对同一批留出示教做[开环对照](data.md#读取开环对照窗口)，再按相同任务条件比较[真机表现](policy_deployment.md#评测口径)。
