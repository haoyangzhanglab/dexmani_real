# Quest 3S / Hand Tracking Streamer 接入与预检

本项目在头显上运行 Hand Tracking Streamer（HTS），在 PC 上用 Python SDK 接收数据。这条路径无需启动 Godot OpenXR。遥操作和 DAgger 从 VR IPC Ring 读取右手数据。独立预检直接读取同一个 `iter_vr_events(source="hand")`，只做统计。

## 环境与版本记录

PC 端的 `hand_tracking_sdk` 来自独立仓库。开发机的 `real_robot` 环境以 editable 方式加载项目旁边的 `../hand-tracking-sdk`。该 fork 在标为 1.1.0 的发行基础上修正了首次接收时间和同批更新。复现实验需记录 Git SHA，仅记录包版本无法区分这些实现。本仓库的 `pyproject.toml` 和 Git 子模块均未安装这个 SDK。[已核对的 SDK 源码](https://github.com/haoyangzhanglab/hand-tracking-sdk/tree/56483cc3b1283d599d8eaa944cebc88b06e16f33)

从本项目根目录，在已有实验 Python 环境执行。第一次部署且目标目录为空时获取配套版本：

```bash
git clone https://github.com/haoyangzhanglab/hand-tracking-sdk.git ../hand-tracking-sdk
git -C ../hand-tracking-sdk switch --detach 56483cc3b1283d599d8eaa944cebc88b06e16f33
python -m pip install -e ../hand-tracking-sdk
python -m pip install -e .
```

已有 SDK 检出的机器可直接核对实际导入路径、版本、提交和工作树状态，并把输出随报告归档：

```bash
python -c "import hand_tracking_sdk as s; from importlib.metadata import version; print(s.__file__, version('hand-tracking-sdk'))"
git -C ../hand-tracking-sdk rev-parse HEAD
git -C ../hand-tracking-sdk status --short
git rev-parse HEAD
```

上游 HTS 源码的 Android Manifest 列出 `quest3s`。本次对照的发送端源码提交为 `1e6395bfb28c49747c36f0719ee71cc5195321fa`。现场仍需用实际 APK 检查手部权限、坐标和数据流。在头显系统设置中开启手部追踪，允许应用请求的权限，在 HTS 中选择 Right 或 Both。选择 Left 单独发送时，预检应无有效右手配对。保持右手静止时仍可能收到新的右手包。记录系统设置中显示的 Horizon OS 版本，并用 ADB 记录型号、构建号和应用版本。[上游设备声明](https://github.com/wengmister/hand-tracking-streamer/blob/1e6395bfb28c49747c36f0719ee71cc5195321fa/hand_tracking_streamer/Assets/Plugins/Android/AndroidManifest.xml)

```bash
adb devices -l
adb shell getprop ro.product.model
adb shell getprop ro.build.fingerprint
adb shell dumpsys package com.wengmister.handtrackingstreamer | grep -E 'versionName|versionCode|HAND_TRACKING'
```

## 连接与启动

**USB TCP**。用数据线连接已启用开发者模式的头显，接受 USB 调试授权。在 PC 执行下列命令，确认 reverse 规则。可从头显应用库启动 HTS，也可用下面的启动命令打开上游包。选择 TCP Wired，目标为 `127.0.0.1:8000`。先在 PC 启动下一节的预检，再在头显按 Start。[上游连接说明](https://github.com/wengmister/hand-tracking-streamer/blob/1e6395bfb28c49747c36f0719ee71cc5195321fa/CONNECTIONS.md)

```bash
adb reverse tcp:8000 tcp:8000
adb reverse --list
adb shell am start -n com.wengmister.handtrackingstreamer/com.unity3d.player.UnityPlayerGameActivity
```

**无线 TCP**。PC 与 Quest 接入同一局域网。在 PC 用 `ip -br -4 addr` 查找头显可达的接口地址。PC 使用默认 `tcp_server` 监听 `0.0.0.0:8000`。HTS 选择 TCP Wireless，填写该接口的 IPv4 地址和端口 8000。使用同一条预检命令。确认该接口允许端口入站。SDK 还支持 `tcp_client`，该配置由 PC 主动连接提供 TCP 服务的对端，`CONFIG.vr.host` 应填对端地址。

**UDP**。可在可信实验配置文件中这样构造 `CONFIG.vr`。让 HTS 向 PC 的局域网地址和相同端口发送，用 `--config path/to/experiment.py` 选择该文件。ADB reverse 只用于 TCP。

```python
from dexmani_real.config.real import RealConfig
from dexmani_real.config.sensor import VRConfig

CONFIG = RealConfig(vr=VRConfig(transport="udp", host="0.0.0.0", port=9000))
```

一个端口只接入一个发送源。SDK 的 TCP server 汇总连接的文本行，所有活动客户端断开时才报告断连。UDP 没有连接边界，长时间静默只表现为超时。多头显、重叠 TCP 连接或多个 UDP 发送者无法在当前数据中按来源区分。UDP 还可能发生丢包、乱序、批量到达。[接收器实现](https://github.com/haoyangzhanglab/hand-tracking-sdk/blob/56483cc3b1283d599d8eaa944cebc88b06e16f33/src/hand_tracking_sdk/transport.py)

## 无机器人预检

```bash
python scripts/check_quest_stream.py \
    --duration 60 \
    --max-age-ms 500 \
    --output artifacts/quest3s_stream_check.json
```

在项目的 Linux 环境运行。省略 `--config` 时采用项目默认值，`--port` 可覆盖实验端口。正常结束或采集中按 Ctrl+C 后，stdout 输出一份严格 JSON，提示写到 stderr。`--output` 只发布到新路径。脚本不初始化机器人、发送运动命令或写 Raw/Zarr。

| 指标 | 如何解读 |
| --- | --- |
| `receiver.lines_received / parse_errors` | 主机读到的行和解析失败数。左手和头部行可增加行数。仅有右腕、仅有关键点或左手流时无法形成有效右手对。 |
| `frames / invalid_frames / stale_frames` | 通过诊断校验的配对观测、被拒观测、其中已过期的配对观测。新鲜帧数为 `frames - stale_frames`。`last_error` 保留最近一次拒绝原因。 |
| `wrist_updates / landmark_updates` | 在已接纳的配对观测中，各分量首次出现或更新的次数。重复使用另一分量不增加其更新数。 |
| `*_sequence_gaps` | 同一连接内，对每路已接纳的相邻更新累加 `新序号 - 旧序号 - 1`。复用同一分量时缺口为 0。计数基于主机解析的右手包，可反映中间观测被跳过。送达 PC 前丢失的 UDP 包不会获得主机序号，不能由此推算网络丢包率。 |
| `*_interarrival_ms` | 每路相邻更新的主机接收间隔。同一批可为 0，断连两侧不计算间隔。 |
| `wrist_landmark_skew_ms / receive_age_ms` | 两路接收时间差的绝对值，以及诊断时刻减去较早接收时刻。间隔、偏差和年龄报告 p50/p95/p99/max，无样本时为 null。与控制循环共用整数纳秒的新鲜度判定，年龄达到阈值即计为过期。 |
| `disconnects / receiver.transport_message` | 已观察到的 TCP 断连次数及最近传输提示。超时可以继续等待。断连后清空配对缓存和诊断基线，重连后两路都到齐才重新统计。历史汇总保留。 |

退出码 0 表示采集期间至少收到一对新鲜、有效的右手数据。1 表示没有这样的观测。配置、SDK、接收器或输出错误返回 2。SDK 缺失或接收器报错会在 JSON 的 `receiver.error` 中具体说明。中断的报告带 `interrupted: true`，也按已收到的数据判定。检查报告是否覆盖完整测试时段、断连后是否恢复，以及实际阈值下两路数据是否持续新鲜。

## 协议、坐标与时间

- 上游 HTS 用 UTF-8 CSV 分别发送右腕的 7 个数（XYZ、四元数 XYZW）与 21×3 个关键点。腕姿来自 Unity 的根姿态，关键点来自 `GetJointPosesFromWrist`，以腕为参考。两者使用相同的 Unity 左手轴约定，但参考坐标系不同，不能将原始关键点当作世界坐标。[发送端实现](https://github.com/wengmister/hand-tracking-streamer/blob/1e6395bfb28c49747c36f0719ee71cc5195321fa/hand_tracking_streamer/Assets/Scripts/HandLandmarkStreamer.cs)
- 项目以米解释位置，两路都按 `(x,y,z) → (z,-x,y)` 变换到 FLU 轴，保留尺度。腕部四元数先归一化、变换基底，再以 WXYZ 传给 IPC。预检在归一化前检查原始模长，允许 HTS 三位小数舍入造成的约 0.001 偏差。实际 APK 的物理尺度需用已知距离复核。
- 原有 21 点顺序为腕 0，拇、食、中、无名、小指各四点，依次占 1–20。现有掌系以腕为原点，腕到中指根 9 为前向，食指根 5 与小指根 17 的差在前向垂面上的投影为侧向，侧向叉乘前向为法向。预检复用相同的掌系和骨长校验。[掌系实现](../dexmani_real/geometry/hand.py)
- SDK 按手侧保存两路最近分量，两路到齐后任一路更新都可发出组合帧。同一路接收时间回退会被组装器忽略。同一数据报或同一 TCP 读块完成的多行允许共用时间戳。项目的两路序号是主机收到相应类型的右手包后递增的计数，单个迭代器在 TCP 重连后继续计数，重启接收器可从头计数。诊断重置后以首对数据为新基线。[组装器实现](https://github.com/haoyangzhanglab/hand-tracking-sdk/blob/56483cc3b1283d599d8eaa944cebc88b06e16f33/src/hand_tracking_sdk/frame.py)
- SDK 的 `last_recv_ts_ns` 取自 PC 的 `monotonic_ns()`。UDP 在读入数据报时打戳，TCP 在读入完成该行的块时打戳，排队的行保留原戳。`VRSample.pose_recv_ts_ns` 和 `landmarks_recv_ts_ns` 分别沿用两路原戳。SDK 组合帧的 `recv_ts_ns` 取较晚值。项目的 `VRSample.recv_ts_ns` 取较早值，写入 IPC 的 `recv_ts_ns` 和 Raw 的 `vr_recv_ts_ns`，任一路过期都影响整帧新鲜度。诊断年龄以预检开始处理该样本的时刻计，IPC 写入与控制循环读取均有各自的时刻。HTS 可选调试头不进入这三个字段。Quest 光学采样时间未知，`receive_age_ms` 仅衡量主机接收后的年龄。[项目接收代码](../dexmani_real/sensor/vr.py) · [Raw 字段](data.md)

## 进入遥操作前

先在典型照明下依次静止、张合、捏合、遮挡再恢复，观察两路更新、年龄、偏差和几何拒绝原因。确认断连后出现新的配对观测，核对腕部轴向和手部尺度。完成这些检查后，按现有流程单独做朝向标定：

```bash
python scripts/calibrate_vr_heading.py --ref wrist --duration 10
```

预检成功只证明本次窗口内收到有效 Quest 数据。进入真机遥操作仍须完成实验原有的标定、设备与安全检查。跟踪丢失、Watchdog、暂停、保持与恢复由现有控制器处理。
