# DAgger 人工纠正

策略先自主执行，操作者在需要时用 VR 接管，纠正后再交还策略。每轮可以多次接管。

**整轮录制，只用人工段训练。** 每个片段从第一个经确认的人工新目标开始。历史不足时重复该段首帧，接管前的策略观测和动作不会进入人工段。暂停或剔除无效行后，后续纠正另起一段。

## 启动会话

先完成[部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。以下命令只做离线预检。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy_with_dagger.py "$policy" --check --device cpu
```

**以下命令连接真机。** 完成[现场检查](../README.md#标定与真机准备)后运行，待命时按 **B** 开始自主执行。

```bash
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

默认录制 RGB-D。只用低维信号训练时可加 `--no-record-rgbd`，模型仍会读取所需的视觉输入。物体点云策略在预检和执行时都需要[指定任务资产](object_reconstruction.md#在线部署)。

## 接管与交还

**人工跟随中按 V 会交还策略。只想换位时先按空格。**

| 当前状态 | 操作与结果 |
| --- | --- |
| 策略执行中 | 按 **V** 请求接管。等臂手停稳，保持右手可见、腕姿和手形稳定 |
| 等待接管 | 看到“人工控制已接管”后再动作。等待中再按 **V** 可取消接管 |
| 人工跟随中 | 按 **空格** 暂停，确认停稳和物体稳定后再移手。此时仍在录制 |
| 人工跟随已暂停 | 稳定腕姿和手形，按 **V** 重新对齐并恢复人工跟随 |
| 纠正完成，仍在人工跟随 | 按 **V** 交还。停稳后策略根据新观测重新预测，随后可自动运动 |

接管使用[相对手形映射](hand_retargeting.md#xhand-手形映射)，无需模仿当前抓握。策略等待视觉输入恢复时也可按 **V** 接管。若提示策略已停用，可完成人工纠正后按 **S** 保存并退出。此时无法交还策略，正常保存的人工段仍可导出。

**S** 或 **C** 结束并保存本轮，**D** 丢弃整轮纠正，**Q** 保存退出，**Esc** 请求软件急停。交接和暂停计入单轮时长。XHand 单独报[过流](hand_retargeting.md#过流与通信异常)时臂手仍可能运动。

## 汇总多轮纠正

保留整个 `session_*/`，先[检查录制](data.md#检查录制)，再合并基础示教和历次纠正。没有有效人工动作的轮次不会产生训练样本。任务、控制周期和导出字段应与基础示教一致，缺少所需物体点云时先[补做标注](object_reconstruction.md#标注与导出)。

沿用首次训练前的[固定留出集](data.md#固定留出集)。每批纠正用一次 `--session 批次名 会话目录`，批次名用于区分不同会话里的同名录制。将下面两个路径换成实际会话目录。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --holdout datasets/pick_apple_holdout.zarr --session r1 "$r1" --session r2 "$r2" \
  --min-window-frames 8 --output datasets/pick_apple_train_r2.zarr
```

检查人工动作占比、剔除原因和段长。`--min-window-frames 8` 只统计段内连续 8 帧的窗口数，短段仍会保留。

[重新训练](data.md#训练策略)时，将 `zarr_path` 指向新训练集，`hydra.run.dir` 指向新实验目录。先在原留出集上比较[开环误差](data.md#开环对照)，再按[相同条件](policy_deployment.md#评测口径)比较自主成功率和人工辅助情况。
