# DAgger 人工纠正

策略先自主执行，操作者在需要时用 VR 接管，纠正后交还策略。一轮可以多次接管。**评估结果覆盖整轮，Raw 只保存人工跟随片段。** 若要采集自主轨迹，用[普通评估](policy_deployment.md#连接真机)的 `--record-raw`。

## 启动会话

先完成[策略部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。[DAgger 入口](../scripts/run_policy_with_dagger.py)自动开启录制，即使模型只用关节状态也需要 RealSense。物体点云策略还要在预检和启动时加 `--task-dir` 指定[任务资产](object_reconstruction.md#在线部署)。

先离线检查模型、VR 标定和控制配置。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy_with_dagger.py "$policy" --check --device cpu
```

**以下命令连接真机。** 待命时按 **B** 开始自主执行。

```bash
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

**人工跟随时按 V 会交还策略。只想换位时先按空格。**

| 当前状态 | 操作 | 系统行为 |
| --- | --- | --- |
| 策略执行 | 按 **V**，保持右手可见且稳定 | 清空策略历史与旧预测，请求臂手保持，等待停稳与 VR 对齐 |
| 等待接管 | 看到“人工控制已接管”后再动作 | 按策略控制频率录制纠正。等待中再按 **V** 可取消接管 |
| 人工跟随，需要换位 | 按**空格**，确认停稳后移手 | 暂停跟随和录制，控制权留在人工侧 |
| 离合或跟踪暂停 | 稳定腕姿和手形，按 **V** | 重新对齐，恢复人工跟随并另起一段 |
| 人工跟随，纠正完成 | 按 **V** | 结束人工片段，停稳后用新观测预测，保持至首条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)以当前人手姿态和机器人实测抓握建立[相对映射](hand_retargeting.md#xhand-手形映射)。操作者无需先模仿机器人的抓握。物体跟踪在轮内丢失时可以接管，交还前需要等跟踪恢复。

若已作废的推理在接管后报错，人工仍可完成当前纠正，本轮无法交还策略，请按 **S** 结束。过流或保持失败按[异常恢复流程](hand_retargeting.md#过流与通信异常)处理。

**S** 或 **C** 保存本轮，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。交接和暂停都计入单轮时长。

## 核对纠正数据

没有完整人工提交的轮次不会生成示教目录。归档时保留整个 `session_*`，包括 `session_result.json` 和同级 `episode_*` 目录。按[数据检查流程](data.md#检查与真机回放)核对人工片段和结束原因。

统计干预时先确定口径。`takeover_requests` 包含可取消的请求，`expert_entries` 统计实际进入人工控制的次数，`expert_submissions` 统计人工完整提交步数，`policy_returns` 统计成功交还次数。一次接管可能因换位或暂停产生多个连续段。

## 汇总多轮纠正

给[导出命令](data.md#导出训练数据)追加 `--session 批次名 会话目录`，每个会话指定一次。基础示教保留原来源 ID，纠正片段按 `r1/episode_001`、`r2/episode_001` 区分。各批次保持任务名和控制周期一致，使用物体点云时先为新增录制做[物体标注](object_reconstruction.md#标注与导出)。

### 跨轮固定验证集

追加示教后，即使固定随机种子，划分也可能改变。先从基础示教中选出完整的留出轮次，单独导出一次。把示例来源 ID 换成实际目录名。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --include "$val" --output datasets/pick_apple_holdout.zarr
```

之后每轮都排除同一批留出来源，合并基础训练示教与截至本轮的全部纠正。下例追加两个会话，沿用上面的 `val`。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --exclude "$val" --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_train_r2.zarr
```

[训练](data.md#共用数据集训练-dp3-和-flowmatch)只传入当轮训练 Zarr，设 `dataset.val_episodes=0`。在固定留出集上按来源 ID 读取[开环窗口](data.md#读取开环对照窗口)，再按相同的[真机评测条件](policy_deployment.md#评测口径)比较各轮模型。
