# DAgger 人工纠正

策略自主执行，操作者在需要纠正时通过 VR 接管，再将控制权交还策略。一轮可以多次接管。**只有人工控制期间完整提交的臂手目标和对应观测进入 Raw。** 每批采集结束后，将审核过的纠正片段与基础示教合并，再重新训练。

## 启动会话

先完成[策略部署准备](policy_deployment.md#启动评估)和 [VR 朝向标定](hand_retargeting.md#对齐-vr-朝向)。此入口自动开启录制，即使策略只使用关节状态，也需要 RealSense。启动不采集手形标定帧，接管时再建立手形锚点。

**以下命令连接真机。** 将 `policy` 换成可信检查点。物体点云策略还要用 `--task-dir` 指定[训练时的任务资产](object_reconstruction.md#在线部署)。

```bash
policy=/path/to/checkpoints/latest.pt
python scripts/run_policy_with_dagger.py "$policy" --output rollouts/pick_apple
```

## 接管与交还

| 阶段 | 操作 | 程序行为 |
| --- | --- | --- |
| 自主运行 | 按 **B** 开始 | 策略按检查点和执行配置控制臂手 |
| 请求接管 | 按 **V**，保持手形稳定 | 停止执行旧的策略序列，等待臂手停稳并建立 VR 映射 |
| 人工纠正 | 看到“人工控制已接管”后再动作 | 按策略控制周期跟随腕姿和手形，记录纠正示范 |
| 交还策略 | 再按 **V** | 结束示范段，停稳后用新观测预测，保持至首条新策略目标提交 |

[接管模块](../dexmani_real/deploy/dagger.py)以实测抓握为零点。接手已有抓握时，操作者无需先摆出与机械手相同的手形。保持右手可见并暂时静止。保持命令确认后，腕姿和关键点都更新才开始计数。以一个新关键点包为基准，随后连续 3 个新包经[指长和对捏映射](hand_retargeting.md#xhand-的-dexroam-映射)后，每条腕尖向量与基准的差值都应在 2 mm 内。只有腕姿更新时不计数，保持回执变化时重新累计。

臂手停稳且输入有效后，取通过检查的**当前帧**作为锚点。首拍保持实测关节角。之后每根指尖的目标等于接管时的机器人指尖位置，加上人手映射向量相对锚点的位移。默认位移比例为 1。每个新包从接管时的实测关节角独立求解，时间正则为零。低通和限速仍从上次完整提交的状态推进。手形沿原路返回时需留出滤波和限速的收敛时间。

食指从外展向内收时最多到中立位。若起点已经内收，允许保持该角度或向外退回。每拍限速后检查[不同手指间的碰撞网格](../dexmani_real/control/collision.py)。遇到相交时，优先在本拍速度预算内让食指向中立位外展，保留其他关节的动作。如果仍相交，则从已确认目标起步。沿选定的关节线段做三次二分，取检查通过的位置。

**实测手姿越过操作限位或起点已经相交时会停止本轮。** 应先核对实测手姿和模型。网格检查无法判断真实接触力，也未覆盖掌部、物体和指令之间的连续运动。

策略因物体跟踪中断而暂停时，暂不能发起新接管。人工控制时若腕姿跳变、VR 断连或手部反馈短暂中断，程序会尝试保持并重新建立映射。等接管提示再次出现后再动作。恢复后的示范另起一段。

**S** 或 **C** 保存并结束本轮，**D** 丢弃本轮全部纠正，**Q** 保存并退出，**Esc** 请求急停。接管和交还都计入[单轮时长](policy_deployment.md#评测口径)，辅助完成的试次应与自主试次分开统计。

## 核对纠正数据

每轮最多保存一份 `dagger_intervention` 录制。没有完整提交的人工动作时，该轮仍保留评估结果，不生成示范目录。先查看会话目录中的 `session_result.json`，再[检查已保存的连续段](data.md#检查与真机回放)。

| 想知道什么 | 查看每轮结果中的字段 |
| --- | --- |
| 接受了多少次接管请求，实际进入人工控制几次 | `takeover_requests`、`expert_entries` |
| 人工完整提交了多少次 | `expert_submissions` |
| 交还后策略重新提交首条目标的次数 | `policy_returns` |
| 保存了哪些可供训练的片段 | `raw.path` 和 `raw.segment_lengths` |

训练窗口不能跨段。以默认 DP3 为例，连续 12 帧能生成 5 个窗口，两个各 6 帧的片段则没有可用窗口。统计纠正数据量时同时检查段长和[可用窗口](data.md#读取开环对照窗口)。

## 汇总多轮纠正

沿用基础示教的任务名、控制周期和[导出字段](data.md#导出训练数据)。只加入审核过的人工纠正，避免把 `policy_rollout` 的自主动作混入示范。使用 `object_pointcloud` 时，先对纠正录制做[物体标注](object_reconstruction.md#标注与导出)。

以下示例中，`r1` 和 `r2` 是自定义的采集批次名。将路径换成实际的 `session_*` 目录，每个目录直接包含 `episode_*`。若只需某次会话的数据，可将该目录直接作为 `export_zarr.py` 的输入。

```bash
r1=rollouts/pick_apple/session_20261210_100000
r2=rollouts/pick_apple/session_20261211_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --session r1 "$r1" --session r2 "$r2" \
  --output datasets/pick_apple_r2.zarr
```

基础示教保留原 ID。同名纠正录制分别记为 `r1/episode_001`、`r2/episode_001`。跨轮保持批次名不变，需要排除某条录制时用完整 ID，例如 `--exclude r1/episode_003`。

### 跨轮固定验证集

追加数据后，相同的随机种子也可能留出不同示教。做跨轮对照时，从基线开始按来源 ID 留出整份 Raw。下面用一份验证示教和第一批纠正演示，`val` 换成实际的基础示教目录名。

```bash
r1=rollouts/pick_apple/session_20261210_100000
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --include "$val" --output datasets/pick_apple_val.zarr
python scripts/export_zarr.py episodes/pick_apple --preset flowmatch \
  --exclude "$val" --session r1 "$r1" --output datasets/pick_apple_train_r1.zarr
```

验证集只导出一次。基线训练集省略 `--session`，后续每轮追加批次时都排除同一批验证 ID。核对两侧 `source_episodes` 没有交集。[训练时](data.md#共用数据集训练-dp3-和-flowmatch)将 `zarr_path` 指向当轮训练集，用 `dataset.val_episodes=0` 关闭二次划分。独立验证集需单独评估。
