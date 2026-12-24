# 环境与实验配置

以下命令从仓库根目录运行，使用 Linux、Bash 和独立的 Python 环境。项目声明 Python ≥ 3.10。建议先用 3.10 对齐原生扩展与设备 SDK。运行时会用到仓库内的模型、模板和预设，开发时采用可编辑安装。

## 按用途安装

只选需要的组合。所有组合都包含[基础依赖](../pyproject.toml)，其中 NumPy 为 1.x，Zarr 为 2.x。

```bash
# 读 Raw、导出关节数据
python -m pip install -e .

# 正运动学、回放预检、Rerun 查看器
python -m pip install -e '.[geometry,visualization]'

# 真机控制、全局热键、VR 手部重定向
python -m pip install -e '.[control,interactive,retargeting,geometry]'
```

| 需要的能力 | 还需准备 |
| --- | --- |
| xArm7 和 XHand | 设备 SDK 分别提供 `xarm.wrapper.XArmAPI` 和 `xhand_controller.xhand_control`。确认控制机可访问机械臂网络和手部串口。 |
| VR | 安装提供 `hand_tracking_sdk` 的 HTS SDK，确认发送端与主机的传输方式和端口一致。 |
| RealSense | 安装 `pyrealsense2`，让当前用户可以打开设备。 |
| 键盘和提示音 | 使用能捕获全局按键的图形会话，检查 Xorg 的 RECORD 扩展及 `pynput`。语音播放使用 `aplay`。 |
| 策略推理 | 在同一环境中安装与训练时匹配的 `dexmani_policy` 和 PyTorch。若训练项目位于同级目录，运行 `python -m pip install -e ../dexmani_policy`。 |
| 物体点云 | 另见[模板与跟踪依赖](data/objects.md)。普通场景点云不需要物体跟踪器。 |

## 为工位留一份小配置

在根目录创建 `workcell.yaml`。示例地址仅作占位。连接设备前请换成实际地址和序列号，并按[工位验收表](lab/calibrate.md)补齐负载、初始姿态和工作范围。

```yaml
arm:
  ip: "192.0.2.10"
hand:
  enabled: true
  device_name: /dev/ttyUSB0
camera:
  serial: null
vr:
  transport: tcp_server
  host: "0.0.0.0"
  port: 8000
environment:
  calibration_dir: local/calibration/lab_a
run:
  device: cpu
  num_episodes: 1
  max_duration_s: 30
```

用即将运行的入口检查参数，保留该脚本要求的任务名、路径等必填参数。打印阶段不连接设备，也不会验证检查点内容、标定精度或输出目录是否可用。

```bash
python scripts/collect_teleop.py lift_cube --config workcell.yaml --record rgbd --print-config
```

- [设备预设](../dexmani_real/configs/presets/devices.yaml)和[实验预设](../dexmani_real/configs/presets/defaults.yaml)提供默认值。`--config` 按键递归覆盖，数组整体替换。重复键和未知字段会报错。
- `session` 展示脚本参数，不写入工位配置。Python 入口从 `dexmani_real.configs.real` 导入 `load_config`，用 `load_config()` 读取预设，或用 `load_config("workcell.yaml")` 加载工位配置。
- 示例用 CPU 做离线预检，策略会话设为一轮，每轮 30 秒。录制示教时 `run.max_duration_s` 必须为正数。策略若需人工结束，可设为字符串 `"none"`。
- 差分逆运动学参数统一放在 `ik` 下，如 `ik.target_speed_deg_s` 和 `ik.max_tracking_error_deg`。设备侧的跟踪误差限制单独由 `arm.max_tracking_error_deg` 控制。
- `environment.calibration_dir` 相对项目根目录解析，默认指向 `dexmani_real/configs/calibration`。自定义 `environment.hand_template_dir` 相对启动目录解析。多工位要分别保存标定。
- 复现实验时一并保存代码版本、配置文件、当时的标定目录和模型来源。修改预设、模板或设备安装位置后，应重新检查同一条处理链。

下一步可[调试新工位](lab/calibrate.md)，也可直接[处理已有记录](data/export.md)。
