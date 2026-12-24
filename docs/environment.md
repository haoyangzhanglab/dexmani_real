# 环境与配置

[返回首页](../README.md) · [工位标定](workcell.md)

先确定这台机器要做什么。离线看录制、操作设备、加载策略所需的环境不同。本文使用 Linux、Bash 和 Python 3.10，命令从仓库根目录运行。完整版本约束以 [pyproject.toml](../pyproject.toml) 为准。

## 按任务安装

### 只处理录制

```bash
python -m pip install -e .
python scripts/visualize_episode.py --help
python scripts/export_zarr.py --help
```

基础包支持查看 Raw 摘要和导出关节数据。`-e` 让解释器直接读取工作区的源码、模型与标定文件。改动同一工作区的标定会影响之后启动的实验。

| 额外需求 | 安装命令 | 主要用途 |
| --- | --- | --- |
| 关节转末端、手部几何、回放预检 | `python -m pip install -e '.[geometry]'` | Pinocchio 正运动学、网格处理 |
| 查看三维录制、预览相机点云 | `python -m pip install -e '.[geometry,visualization]'` | Rerun、Open3D |
| 物体资产与跟踪 | `python -m pip install -e 'third_party/cordvip_geometry[mesh,vision,cloud]'` | 本地几何包，后端和权重见[物体跟踪](objects.md) |

### 操作臂手

```bash
python -m pip install -e '.[control,interactive,retargeting,geometry]'
```

`control` 提供 Pink、DAQP、Pinocchio 和 Ruckig。`interactive` 提供全局键盘监听。`retargeting` 提供 dex-retargeting 和 NLopt。项目要求 NumPy 低于 2，合并策略环境时请保留这个约束。

设备 SDK 由工位提供。下表列出代码实际导入的模块，按用到的设备安装。列出的版本供核对开发环境时参考。

| 设备 | 导入名 | 接入点 |
| --- | --- | --- |
| xArm7 | `xarm.wrapper.XArmAPI` | `xarm-python-sdk` 1.18.4，控制器网络地址 |
| XHand 右手 | `xhand_controller.xhand_control` | 厂商 Python 绑定 1.5.2，串口或 EtherCAT |
| RealSense | `pyrealsense2` | 与相机、系统和 Python 匹配的 librealsense 绑定 |
| VR | `hand_tracking_sdk` | Hand Tracking Streamer，SDK 1.1.0 |

若已将 HTS SDK 放在相邻目录，可执行 `python -m pip install -e ../hand-tracking-sdk`。交互操作需要可用的桌面会话及全局按键监听权限。语音提示调用系统的 `aplay`。请以终端状态和设备反馈为准。

### 加载策略

若训练仓库位于 `../dexmani_policy`，在同一解释器中安装对应版本。只处理 Raw 时可以跳过。

```bash
python -m pip install -e ../dexmani_policy
python -c 'from dexmani_policy.deployment import load_policy'
```

需要核对的是生成检查点时的模型实现、权重、推理参数与当前环境的匹配关系。用[策略预检](deployment.md)检查实际模型，不能仅凭模块可导入判断兼容性。

## 把工位差异放在一个 YAML 中

[devices.yaml](../dexmani_real/configs/presets/devices.yaml) 定义设备地址、负载和控制频率，[defaults.yaml](../dexmani_real/configs/presets/defaults.yaml) 定义实验参数。建议单独保存一份 `workcell.yaml`。下面的值仅用于演示配置覆盖，真机地址、串口和序列号要按现场修改。

```yaml
arm:
  ip: "192.168.1.111"
hand:
  device_name: "/dev/ttyUSB0"
camera:
  serial: null
vr:
  transport: tcp_server
  host: "0.0.0.0"
  port: 8000
run:
  max_duration_s: 30.0
```

仅接一台相机时可以自动选择。多台相机请将 `serial` 写成加引号的字符串。`vr.transport` 可取 `tcp_server`、`tcp_client` 或 `udp`。核对发送端的传输方向、地址和端口。

[配置加载器](../dexmani_real/configs/real.py)按键递归合并映射，列表整项替换。每次传一份 `--config`。显式传入的 CLI 参数覆盖对应配置。重复键、未知配置项和非有限数值会被拒绝。`run.max_duration_s` 在 YAML 中必须是正数，策略入口另支持 `--max-duration none`。

```bash
python scripts/collect_teleop.py move_block --config workcell.yaml --print-config
python scripts/run_policy.py --config workcell.yaml --num-episodes 1 --print-config
```

第一份输出中 `session.task_name` 应为 `move_block`，第二份中 `run.num_episodes` 应为 1。两者都应显示 `run.max_duration_s: 30.0`。预览输出的 `session` 存放入口参数，不能把整份输出直接当成下一次的配置文件。

## 命令能验证什么

| 入口 | 实际工作 | 仍需另外确认 |
| --- | --- | --- |
| 任意脚本 `--print-config` | 解析参数，合并配置，输出 YAML | 文件能否读取、设备能否连接、权重是否可用 |
| `visualize_episode.py --info` | 读取录制、检查回执、列出候选段 | 图像质量、任务成败、真实接触 |
| `replay_episode.py --check` | 检查选段、关节目标、步长，报告工作空间偏离 | 当前实测起点、周边障碍物和执行条件 |
| 策略脚本 `--check` | 加载检查点，核对输入、动作和调度配置 | 在线推理耗时、相机和设备反馈 |

`--check` 与 `--print-config` 互斥。单独加 `--no-record`、`--no-record-rgbd` 或 `--no-hand` 仍会连接设备。
