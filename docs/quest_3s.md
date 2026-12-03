# Quest 3S / Hand Tracking Streamer 接入与预检

## 当前数据路径

本项目通过外部 Hand Tracking Streamer（HTS）应用和 `hand_tracking_sdk` 接收 VR 数据，不是直接从 Quest Android 进程读取 OpenXR 数据。

```text
Quest 3S
  └── Hand Tracking Streamer
        └── HTS transport
              └── hand_tracking_sdk
                    └── dexmani_real/sensor/vr.py
                          └── host receive timestamps + sequence IDs
                                └── IPC VR ring
                                      └── Teleoperation / DAgger
```

当前控制输入使用右手 Wrist Pose 和 21 个右手关键点。接收时刻是 PC 主机单调时钟，不是 Quest 光学采样时间。不能据此声称获得了端到端光学追踪延迟。

Quest 3S 的实际兼容性取决于头显系统版本、HTS APK 构建和手部追踪权限。仓库的 HTS 接收端能够解析数据，不等于任意 HTS APK 已经在 Quest 3S 上完成验证。

当前 `pyproject.toml` 没有声明 `hand_tracking_sdk`，它属于现有 VR 接入所需的外部 SDK，需按项目使用的 HTS 客户端版本单独安装。仓库未提供可验证的统一发行包版本，因此不要猜测包名或版本号。部署记录应包含头显型号、系统版本、HTS 应用版本和 `hand_tracking_sdk` 的实际来源/版本（若可查询）。

## 头显准备

1. 在 Quest 3S 系统设置中启用手部追踪，并按实验需要允许手部追踪权限。
2. 打开与项目 HTS 协议兼容的 Hand Tracking Streamer。
3. 启用右手 Wrist 与 Hand Landmarks 数据流。
4. 开始发送后再运行 PC 端预检。
5. 预检完成后再运行朝向标定和遥操作启动流程。

当前 `iter_vr_events(source="hand")` 只接纳右手数据；左手包会被忽略。

## 连接方式

默认配置：`VRConfig(transport="tcp_server", host="0.0.0.0", port=8000)`。

**有线 USB / ADB reverse**

PC 启动 TCP server 后，Quest HTS 客户端连接反向映射端口。典型命令：

```bash
adb reverse tcp:8000 tcp:8000
```

头显应用目标地址通常为 `127.0.0.1:8000`，以 HTS 应用的连接配置为准。

**无线 TCP**

PC 使用 Quest 可访问的网络接口监听，HTS 客户端填写 PC 局域网 IP 和端口。确认防火墙允许该端口入站连接，不要将调试端口直接暴露到公网。

**UDP**

只有 HTS 客户端明确配置为 UDP 时才选择 `transport="udp"`。UDP 不保证可靠、有序交付，应结合序号缺口和数据新鲜度诊断。

## 无机器人预检

安装项目运行环境及其配套 `hand_tracking_sdk` 后执行：

```bash
python scripts/check_quest_stream.py --duration 30
```

可选参数：

```bash
python scripts/check_quest_stream.py \
  --config path/to/experiment.py \
  --port 8000 \
  --duration 60 \
  --max-age-ms 500 \
  --output artifacts/quest3s_stream_check.json
```

该脚本只打开 VR 接收端，不连接 xArm7 或 XHand，不发送机器人命令，不写入 Raw/Zarr。

它检查 HTS 行接收数、解析错误、成对腕部/关键点帧数、两路接收间隔、包间时间偏差、接收数据年龄、序号缺口、断连次数和几何无效帧。

输出的间隔、偏差和年龄均为主机接收侧指标，不能代替 Quest 内部采样频率或光学追踪延迟。建议在正常照明和典型工作距离下至少采集 30 秒，再分别测试静止手掌、快速开合、Pinch、短暂遮挡和重新进入视野。

预检返回 0 只表示至少收到一帧有效右手数据，不代表完整遥操作验收通过。请结合 JSON 中的丢包、年龄、偏差和几何错误指标判断是否适合进入下一步。

## 后续标定

预检通过后，按项目现有流程执行：

```bash
python scripts/calibrate_vr_heading.py --ref wrist --duration 10
```

之后再运行 `scripts/collect_teleop.py`。VR 断连、输入过期和追踪跳变仍由现有控制器暂停、保持和重新锚定逻辑处理。预检脚本不修改这些安全策略。
