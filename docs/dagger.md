# DAgger 人工纠正

策略自主执行，操作者用 VR 接管并纠正，再把控制权交还策略。一轮可多次接管。**评估结果覆盖整轮，Raw 只保存人工跟随片段。** 需要自主轨迹时，用[普通评估](policy_deployment.md#连接真机)的 `--record-raw`。

## 启动会话

先完成[部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。[DAgger 入口](../scripts/run_policy_with_dagger.py)默认录制 RGB-D。若模型无需视觉输入，且后续训练也不需要图像或物体标注，可加 `--no-record-rgbd`。物体点云策略在预检和运行时都要指定[任务资产](object_reconstruction.md#在线部署)。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy_with_dagger.py "$policy" --check --device cpu
```

**以下命令连接真机。** 完成[现场检查](../README.md#标定与真机准备)后，待命时按 **B** 开始自主执行。

```bash
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

**人工跟随时，按 V 会交还策略。只想换位时先按空格。**

| 当前状态 | 操作 | 系统行为 |
| --- | --- | --- |
| 策略执行 | 按 **V**，保持右手可见且稳定 | 清空策略历史与旧预测，请求臂手保持，等待停稳和 VR 对齐 |
| 等待接管 | 看到“人工控制已接管”后再动作 | 接管后按策略控制频率录制纠正。等待中再按 **V** 可取消接管 |
| 人工跟随，需要换位 | 按**空格**，确认停稳后移手 | 暂停跟随和录制，控制权留在人工侧 |
| 人工跟随已暂停 | 稳定腕姿和手形，按 **V** | 重新对齐，恢复人工跟随并另起一段 |
| 人工跟随，纠正完成 | 按 **V** | 结束人工片段，停稳后用新观测预测，保持至首条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)以当前人手姿态和机器人实测抓握建立[相对映射](hand_retargeting.md#xhand-手形映射)。轮内物体跟踪丢失时可以接管，交还前需等跟踪恢复。若推理报错导致策略不可用，完成当前纠正后按 **S** 结束。

**S** 或 **C** 保存，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。交接和暂停计入单轮时长。过流或保持失败按[异常恢复流程](hand_retargeting.md#过流与通信异常)处理。

## 汇总多轮纠正

未完整提交人工动作的轮次不会生成示教目录。保留整个 `session_*`，按[评测口径](policy_deployment.md#评测口径)核对人工辅助情况，按[录制检查流程](data.md#检查与真机回放)核对纠正片段。一次接管可能因换位或暂停产生多个连续段。

首次训练前[固定留出集](data.md#固定留出集)。追加示教会改变候选集合，仅固定随机种子无法保证跨轮划分一致。每轮将基础示教与截至本轮的所有纠正合并，保持任务、控制周期和导出字段一致。使用物体点云时先[标注新增录制](object_reconstruction.md#标注与导出)。

每个会话用一次 `--session 批次名 会话目录`。下例沿用 DP3 与 FlowMatch 的留出集，两个会话的同名录制分别以 `r1/episode_001`、`r2/episode_001` 标识。将会话目录换成实际路径。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --holdout datasets/pick_apple_holdout.zarr --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_train_r2.zarr
```

[重新训练](data.md#共用数据集训练-dp3-和-flowmatch)时，将 `zarr_path` 换成当轮训练集，`hydra.run.dir` 指向新目录，保留 `dataset.val_episodes=0`。在原留出集上比较[开环误差](data.md#读取开环对照窗口)，再在相同真机条件下分别统计自主表现和人工辅助情况。
