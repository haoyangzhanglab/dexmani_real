[DexMani Real](../README.md) / 03

# 审核录制与选择回放区间

先判断整轮是否正常结束，再检查每一拍的提交证据，最后选择连续区间。即使文件中有看似完整的轨迹，收尾时的设备故障也可能让整轮不适合回放。

## 第一次打开录制

下文用 `episodes/pick/episode_0001` 代表一轮已发布的 Raw v2。这个目录只是命名示例，请把 `EPISODE` 改为实际路径。普通示教默认按时间命名，策略会话按轮号命名。

```bash
export EPISODE=episodes/pick/episode_0001
python scripts/visualize_episode.py "$EPISODE" --info
```

`--info` 不启动三维界面，也不解码视频。先读三处结果。

1. **来源和结束原因**。核对任务、控制频率和 `collection_source`。文件的结束原因与会话最终结果分别来自 HDF5 和 `episode.json`。两者都应属于 `operator`、`quit`、`duration_complete` 之一，同时没有截断、提交故障或错误阶段。
2. **提交记录和未通过原因**。关注 `arm_unconfirmed`、`hand_unconfirmed`、回执顺序异常和 `overcurrent`。即使臂侧伺服成功，手侧仍可能没有及时确认。存在归属不明的过流事件时应单独复核。
3. **回放候选段**。输出按控制来源列出从 0 开始的段号和 Raw 行区间。候选段说明这些行通过了回执审核。整轮结束状态、当前限位与起点仍需单独检查。

若有 RGB-D、XHand 和相应标定，安装 [可视化依赖](setup.md#按用途安装) 后，可对比控制拍读取的最新状态与对齐后的状态。

```bash
python scripts/visualize_episode.py "$EPISODE" --max-frames 80
python scripts/visualize_episode.py "$EPISODE" --aligned --max-frames 80
```

`--no-point-cloud` 关闭相机场景云，`--no-hoi` 跳过物体标注。无图像的低维录制直接使用 `--info`。

## 理解一个目录

```text
episode_*/
├── data.h5        设备流、控制拍、命令和录制参数
├── episode.json   最终结束原因、异常与提交故障
├── rgb.mp4        启用图像录制时保存的彩色帧
└── hoi.h5         可选的离线物体跟踪结果
```

[发布逻辑](../dexmani_real/datasets/raw/files.py)先写 `.tmp_episode_*`，成功收尾后才发布。不要把暂存目录改名当成已完成的录制。若提交故障无法随 Raw 发布，同级目录可能出现 `episode_*.submission-failures.json`，即使这一轮选择了丢弃，也要核对该报告。

### 三种索引不能混用

控制拍用行号，设备流用各自的样本序号，视频用彩色帧的时间戳。要复查一次动作，先确定 Raw 行号，再从这一行出发查命令和观测。

| 问题 | `data.h5` 中的位置 | 对应关系 |
| --- | --- | --- |
| 这一拍看到了哪些数据 | `control/ticks` | 一行一个控制拍。`slot` 是调度位置，跳拍后可能不等于行号 |
| 这一拍发出了什么 | `control/commands` | 用 `tick` 关联控制拍。位置命令可以缺席，拍间还可以有独立的臂制动和手部保持 |
| 设备何时产生可用反馈 | `streams/arm`、`hand`、`camera`、`vr` 等 | 各流独立计数。使用控制拍保存的对应序号，按 `sequence` 查找 |
| 为什么发生中断 | `control/events`、`streams/overcurrent` | 事件有独立时间，也可能发生在两个控制拍之间 |
| 当时使用哪套配置 | `meta` 的属性 | 查看 `effective_parameters`、关节名、单位、相机序列号与标定 |

相机的彩色和深度通道分别记录主机首次收到该帧的时刻。重复的彩色帧可以和新深度帧配对，[写入器](../dexmani_real/datasets/raw/writer.py)只编码一次该彩色帧。`streams/depth` 保存原生深度，读取米制深度时乘以 `depth_scale`。不能拿控制拍行号直接索引视频。

### 从控制拍找回动作证据

下面的代码使用上面导出的 `EPISODE` 环境变量。[RawEpisodeReader](../dexmani_real/datasets/raw/reader.py)已把位置请求映射回控制拍，并单独处理保持边界。

```python
import os

from dexmani_real.datasets.raw.reader import RawEpisodeReader

with RawEpisodeReader(os.environ["EPISODE"]) as raw:
    print(raw.source_metadata())
    print(raw.replay_ranges)
    for i in range(min(8, raw.num_ticks)):
        request = raw.actions[i]
        print(i, int(raw.ticks["slot"][i]), request["kind"].decode(), raw.rejection[i])
        if raw.replayable[i]:
            print("原始请求", request["request"][: request["request_size"]])
            print("已提交目标", raw.targets[i])
```

读同一拍时，沿这条顺序核实含义。

| 阶段 | 字段 | 能回答的问题 |
| --- | --- | --- |
| 生成请求 | `source`、`kind`、`request` | 谁提出动作，是否重发。VR 记录滤波后的腕姿，策略记录所选的模型动作 |
| 发布目标 | `arm_target`、`hand_target`、`arm_published_ns` | IK、限速等处理后提交了什么，何时发布到臂侧邮箱 |
| 获得回执 | `servo_started_ns`、`servo_returned_ns`、`servo_ok`、`sdk_reply_ns`、`sdk_codes`、`hand_confirmed_ns` | 臂目标的首次伺服调用是否成功，手部写入和上层确认是否按时完成 |
| 观察运动 | 后续臂手反馈的 `qpos` 和时间戳 | 关节实际如何移动，何时接近目标 |

[回执判定](../dexmani_real/datasets/raw/actions.py)还会核对命令先后关系和过流事件。控制权改变、保持、控制时钟中断、跳槽或 `generation` 改变都能使相邻行断开。有效的重发可以保留在回放区间里。

## 选一段做离线预检

假设摘要显示第 0 段为 `[0, 4)`，第 1 段为 `[4, 6)`。下面两条命令分别检查第一整段和其中的第 1、2、3 行。

```bash
python scripts/replay_episode.py "$EPISODE" --check --segment 0
python scripts/replay_episode.py "$EPISODE" --check --rows 1 4
```

`--segment` 和 `--rows` 二选一，只有一个候选段时可以省略。区间右端不包含在内。`--rows 1 5` 会跨过上例的分界，即使两端的动作都合格也会被拒绝。

[回放预检](../dexmani_real/experiments/replay.py)要求录制和当前配置都启用 XHand，检查全轮结束状态、实测值、目标范围和相邻步长。末端超出名义工作区会给出警告。预检通过不表示轨迹无碰撞。中断录制不能通过缩短回放区间绕过整轮审核。

## 真机回放的区别

**传入 `--execute` 会连接设备并在检查通过后直接开始回放，无需按 `B`。** 执行前独立确认现场防护、路径净空、物体状态和当前姿态。每个关节的实测值都要接近首行目标，`replay.max_start_error_deg` 最多为 10°。程序不会先生成一条到起点的过渡轨迹。

回放逐行提交保存的绝对目标，以 Raw 标称周期安排下一行，同时遵守提交间隔和反馈期限。它不会复刻原录制中的网络抖动。`S` 停止，`Q` 退出，`Esc` 请求软件急停。完整播放结束后，`H` 请求回位再退出，`S` 或 `Q` 直接退出。

下一步 · [从控制拍构建训练样本](training_data.md)
