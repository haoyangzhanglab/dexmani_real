# DAgger 人工纠正

策略先自主执行，操作者在需要时用 VR 接管，纠正后交还策略。一轮内可以多次接管。**评估结果覆盖整轮，Raw 只保存人工跟随片段。** 要采集自主轨迹，使用[普通评估](policy_deployment.md#连接真机)的 `--record-raw`。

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

**人工跟随时，按 V 会交还策略。只想换位时先按空格。**

| 当前状态 | 操作 | 结果 |
| --- | --- | --- |
| 策略执行中 | 按 **V**，保持右手可见且稳定 | 丢弃旧预测，请求臂手保持，等待停稳与 VR 对齐 |
| 等待接管 | 看到“人工控制已接管”后再动作 | 按策略控制频率录制纠正。等待中再按 **V** 会取消接管，进入交还流程 |
| 人工跟随，需要换位 | 按**空格**，确认停稳后移手 | 暂停跟随与录制，控制权留在人工侧 |
| 离合或跟踪暂停 | 稳定腕姿和手形，按 **V** | 重新对齐，恢复人工跟随并另起一段 |
| 人工跟随，纠正完成 | 按 **V** | 结束人工片段，停稳后用新观测预测，保持至首条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)用当前人手姿态与机器人实测抓握建立[相对映射](hand_retargeting.md#xhand-手形映射)。首拍保持抓握，随后跟随开合变化。短暂通信中断后，若 VR 持续有效，系统可自动重新对齐。出现跟踪暂停提示时，先检查现场和 VR 再按 **V**。

物体点云策略开始本轮前需要有效跟踪。轮内物体暂时丢失时可以接管，交还时需等跟踪恢复。若模型已报错，按 **S** 结束本轮。过流或保持失败按[异常恢复流程](hand_retargeting.md#过流与通信异常)处理。

**S** 或 **C** 保存本轮，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。交接与暂停均计入单轮时长。

## 核对纠正数据

在 `session_result.json` 中区分接管请求次数 `takeover_requests`、实际进入人工控制次数 `expert_entries`、人工提交步数 `expert_submissions` 和成功交还次数 `policy_returns`。接管请求可以取消，暂停恢复也可能产生新的人工片段。比较模型时，明确采用哪种干预计数，并分开统计自主与辅助完成。

没有完整人工提交的轮次不会生成示教目录。归档时移动整个 `session_*`，保留 `session_result.json` 与同级的 `episode_*` 目录。导出前按[数据检查流程](data.md#检查与真机回放)核对纠正片段。

## 汇总多轮纠正

保持任务名、控制周期和字段与基础示教一致。若使用物体点云，先为新增录制做[物体标注](object_reconstruction.md#标注与导出)。把示例路径替换为直接包含 `episode_*` 的会话目录。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_r2.zarr
```

基础示教保留原来源 ID。命名会话用 `r1/episode_001` 和 `r2/episode_001` 区分同名录制。跨轮保持批次名一致，每份录制只加入一次。

### 跨轮固定验证集

追加示教会改变随机划分。若要比较多轮模型，先选好完整 Raw，单独导出一次留出集。之后每轮训练都排除同一批来源。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --include "$val" --output datasets/pick_apple_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --exclude "$val" --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_train_r2.zarr
```

[训练](data.md#共用数据集训练-dp3-和-flowmatch)只传入当轮训练 Zarr，设 `dataset.val_episodes=0`。在固定留出集上按来源 ID 读取[开环窗口](data.md#读取开环对照窗口)，再按相同的[真机评测条件](policy_deployment.md#评测口径)比较各轮模型。
