# 审查一条录制，决定能否回放

[返回首页](../README.md) · [录制示教](operation.md) · [训练集制作](export.md)

先判断整轮是否正常结束，再看哪些控制拍有可靠的动作记录，最后核实现场是否允许执行。前两步可以完全离线完成。

## 找到已发布的 Raw v2

```bash
EP=episodes/move_block/episode_20261224_140000
python scripts/visualize_episode.py "$EP" --info
```

| 文件 | 排查时看什么 |
| --- | --- |
| `data.h5` | 控制拍、原生传感器流、动作提交、回执和事件，启用相机时还有深度与图像时间 |
| `episode.json` | 最终结束原因、错误阶段和提交失败详情 |
| `rgb.mp4` | 启用 RGB-D 时的彩色帧，用相机索引和深度对应 |
| `hoi.h5` | 可选的[物体标注](objects.md)，与原始采集分开保存 |

`.tmp_episode_*` 是暂存目录。写入中断后不要改名当作成品。旁边若出现 `episode_*.submission-failures.json`，表示提交失败信息未能随 Raw 一起发布。单独保留这份故障记录。

## 读懂摘要

1. **整轮结束情况**。文件结束原因和最终结果都应属于 `operator`、`quit`、`duration_complete`，同时没有录制截断、提交失败或错误阶段。录制可能先结束，停机时才出错，所以要看两处结果。
2. **控制拍的证据**。比较总行数、`new`、`resend`、首次伺服成功数和拒绝原因。传感器有自己的频率，原生样本数可以与控制拍数不同。
3. **过流与保持**。检查过流事件数、关联到位置动作的数量、未明确归属数及末次手部保持。未明确归属的事件要结合时间和实际接触调查。
4. **候选段**。段号和行号从 0 开始，区间左闭右开。`[12, 28)` 包含第 12 至 27 拍。断拍、缺少回执、控制者切换等都会影响分段。整轮中断时仍可能列出候选段，回放入口会拒绝这样的录制。

| 首要拒绝原因 | 下一步 |
| --- | --- |
| `no_action`、跳拍原因或未完成的提交阶段 | 查该拍的 `skip_reason`、事件和 `stage`，确认是暂停、等待还是部分提交 |
| `arm_unconfirmed` / `hand_unconfirmed` | 查看臂首次伺服或手部 SDK 写入与确认记录 |
| `arm_receipt_order` / `hand_receipt_order` | 查看相邻命令及同次写入的时间顺序 |
| `overcurrent` / `hand_disabled` | 核查过流关联或录制配置。该拍缺少可用的完整臂手动作 |

摘要每拍只显示首要拒绝原因。需要核对其他条件时，按[数据与时序](data-model.md)定位原始记录。

## 用图像复核

包含 RGB-D 和 XHand 的录制可用 Rerun 查看。先按原生时间看追踪和接触，再用 `--aligned` 看控制拍对应的观测。精简录制用 `--info`。

```bash
python scripts/visualize_episode.py "$EP" --max-frames 120
python scripts/visualize_episode.py "$EP" --aligned --max-frames 120
```

只看图像和机器人时可加 `--no-point-cloud`。想隔离物体标注影响时加 `--no-hoi`。检查物体轮廓和指尖位置、夹取时刻和触觉变化、松手后物体是否稳定。任务成败需要结合这些证据另行判断。

## 离线检查选段

使用与拟执行时相同的 [workcell.yaml](environment.md)。下面两种选法任选一种，第二条假设第 12 至 27 拍完全包含在同一候选段内。

```bash
python scripts/replay_episode.py "$EP" --config workcell.yaml --check --segment 0
python scripts/replay_episode.py "$EP" --config workcell.yaml --check --rows 12 28
```

默认只预检。仅有一段时可以省略选择参数。预检要求录制和当前配置都启用 XHand，检查实测值、目标关节限位和相邻目标在标称周期内的速度预算。单拍区间也能选中，它仍会提交一次目标。

**请逐条处理工作空间警告。** `--check` 会用正运动学分别计算提交目标和同拍实测的末端位置，列出超出名义工作区的行。警告本身不会阻止执行，`--execute` 也不会重复这项报告。预检没有验证整臂碰撞、物体位置或当前机器人起点。

## 真机执行

**下面的命令会在设备准备和起点检查通过后直接运动，无需按 `B`。** 执行前复核选段、现场、负载、抓握和急停。程序不会自动把设备送到首行。每个实测关节与首行目标的偏差都必须在 `replay.max_start_error_deg` 内，默认 10°，只允许收紧。首步还须满足从实测位置出发的速度约束。

```bash
python scripts/replay_episode.py "$EP" --config workcell.yaml --execute --segment 0
```

回放按 Raw 标称频率逐行提交绝对关节目标，原实验的卡顿时长不会被复现。运行中 `S` 或 `Q` 取消，`Esc` 请求软件急停。末行提交返回后默认驻留 0.5 秒，停稳后 `S` 或 `Q` 直接退出。确认可以放开物体并回位时才按 `H`，回位一次后退出。

[发布逻辑](../dexmani_real/datasets/raw/recorder.py) · [回执判定](../dexmani_real/datasets/raw/actions.py) · [读入与选段](../dexmani_real/datasets/raw/reader.py) · [回放执行](../dexmani_real/experiments/replay.py)
