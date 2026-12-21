# DAgger 人工纠正

策略先自主执行，操作者在需要时用 VR 接管，纠正后再交还策略。每轮可以多次接管。**评估摘要覆盖整轮，Raw 只保存人工跟随片段。** 要录制自主轨迹，使用[普通评估](policy_deployment.md#连接真机)的 `--record-raw`。

## 启动会话

先完成[部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。[DAgger 入口](../scripts/run_policy_with_dagger.py)默认录制 RGB-D。后续训练需要 RGB、场景点云或物体点云时，保留默认设置。若纠正数据仅用于低维训练，可加 `--no-record-rgbd`，模型仍会读取所需的视觉输入。物体点云策略还需指定[任务资产](object_reconstruction.md#在线部署)。

先离线加载检查点，核对控制频率、观测字段和 VR 标定。

```bash
policy=../dexmani_policy/experiments/pick_apple/dp3
python scripts/run_policy_with_dagger.py "$policy" --check --device cpu
```

**以下命令连接真机。** 完成[现场检查](../README.md#标定与真机准备)后运行，待命时按 **B** 开始自主执行。

```bash
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

**人工跟随时，按 V 会交还策略。只想换位时先按空格。**

| 当前状态 | 操作 | 结果 |
| --- | --- | --- |
| 策略执行中 | 按 **V**，保持右手可见且稳定 | 请求臂手保持，清空旧预测和历史，等待停稳与 VR 对齐 |
| 等待接管 | 看到“人工控制已接管”后再动作 | 按策略控制频率录制人工纠正。等待中再按 **V** 可取消接管 |
| 人工跟随中，需要换位 | 按 **空格**，确认停稳后移手 | 暂停跟随和录制，控制权留在人工侧 |
| 人工跟随已暂停 | 稳定腕姿和手形，按 **V** | 重新对齐，恢复人工跟随并另起一段 |
| 人工跟随中，纠正完成 | 按 **V** | 结束人工片段，停稳后用新观测预测，保持至首条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)以当前人手姿态和机器人实测抓握建立[相对映射](hand_retargeting.md#xhand-手形映射)。物体跟踪丢失时可以接管，交还前需等跟踪恢复。若推理报错导致策略不可用，完成纠正后按 **S** 结束。

**S** 或 **C** 保存，**D** 丢弃本轮全部纠正，**Q** 保存退出，**Esc** 请求软件急停。交接和暂停计入单轮时长。策略执行与人工接管期间，XHand 单独过流只打印提示，详见[过流与通信异常](hand_retargeting.md#过流与通信异常)。

## 汇总多轮纠正

1. 保留整个 `session_*/`。按[评测口径](policy_deployment.md#评测口径)区分自主和辅助轮次，再[检查纠正片段](data.md#检查与真机回放)。没有完整人工提交时不会生成有效示教。一次接管可因暂停而产生多个连续段。
2. 沿用首次训练前的[固定留出集](data.md#固定留出集)。合并基础示教和截至本轮的所有纠正，保持任务、控制周期和导出字段一致。使用物体点云时先[标注新增录制](object_reconstruction.md#标注与导出)。
3. 每批纠正用一次 `--session 批次名 会话目录`。下面沿用 DP3 示例，用 `r1` 和 `r2` 区分不同会话中的同名录制。将路径换成实际会话目录。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset dp3 \
  --holdout datasets/pick_apple_holdout.zarr --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_train_r2.zarr
```

[重新训练](data.md#训练策略)时，将 `zarr_path` 指向新的训练集，`hydra.run.dir` 指向新的实验目录，保留 `dataset.val_episodes=0`。先在原留出集上比较[开环误差](data.md#开环对照)，再在相同真机条件下比较自主完成率和人工辅助情况。
