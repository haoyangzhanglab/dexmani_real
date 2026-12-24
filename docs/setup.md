[DexMani Real](../README.md) / 01

# 配置设备与标定坐标系

在 `pick` 任务中，机械臂要沿操作者的手势移动，彩色图上的方块也要落在正确的基座坐标上。这是两件独立的事。前者依赖 VR 朝向，后者依赖相机外参。场景去桌面还需要同一基座系下的桌面平面。

## 按用途安装

在仓库根目录、同一个 Python 环境中执行。第一次只想检查已有 Raw，可以先安装基础包。

```bash
python -m pip install -e .
```

| 用途 | 在基础包上增加 | 还需要什么 |
| --- | --- | --- |
| 查看录制摘要、导出关节数据 | 无 | 已发布的 Raw |
| 回放预检、末端位姿、手部几何 | `geometry` | 随包的机器人模型，手部点云还需要模板 |
| 交互查看 RGB-D 和点云 | `geometry,visualization` | 图形环境 |
| VR 示教与人工接管 | `control,retargeting,interactive` | VR 串流、臂手 SDK，录制 RGB-D 时还要相机 SDK |
| 策略运行 | 按观测、控制和接管方式选择上面的依赖 | 同一环境可以导入 `dexmani_policy.deployment`，使用与模型匹配的推理环境 |

例如，准备一台兼顾示教和数据处理的工作站可以运行下列命令。各依赖组的版本在 [pyproject.toml](../pyproject.toml) 中。

```bash
python -m pip install -e '.[interactive,control,retargeting,geometry,visualization]'
```

设备绑定由工位单独提供。可按需检查模块能否导入，导入成功仍需核对设备地址与实际连接。

| 硬件或软件 | Python 接口 | 重点核对的实验参数 |
| --- | --- | --- |
| xArm7 | `xarm.wrapper.XArmAPI` | `arm.ip`、末端负载质量 `tcp_load_mass_kg` 和重心 `tcp_load_cog_mm` |
| 右手 XHand | `xhand_controller.xhand_control` | `hand.comm_type`、`device_name`、`device_id`、关节顺序 |
| RealSense | `pyrealsense2` | `camera.serial`、宽高、帧率。序列号写成字符串 |
| Hand Tracking Streamer | `hand_tracking_sdk` | `vr.transport`、`host`、`port` 与发流端相匹配 |

## 给实验一份可复用的配置

[设备默认值](../dexmani_real/configs/presets/devices.yaml)和[实验默认值](../dexmani_real/configs/presets/defaults.yaml)一起构成基础配置。某次实验只覆盖变化的字段。将下面的内容保存为 `pick.yaml`。

```yaml
run:
  max_duration_s: 45
  num_episodes: 3
  seed: 17
teleop:
  control_hz: 16
```

```bash
python scripts/collect_teleop.py pick --config pick.yaml --print-config
python scripts/run_policy.py --config pick.yaml --num-episodes 1 --print-config
```

第一条显示 16 Hz 的示教频率和 45 秒的录制上限。第二条显式指定 1 轮，覆盖文件中的 3 轮，保留种子 17。`run.num_episodes` 限制策略试次，手动采集由操作者逐轮开始。部署周期另由检查点和 `execution.control_dt_s` 决定。

[加载器](../dexmani_real/configs/real.py)接受一份 `.yaml` 或 `.yml`，逐字段合并，遇到未知字段会报错。`--print-config` 输出的 `session` 是这个脚本的命令行参数。要复现实验，保存原始覆盖文件、启动命令和标定结果，别把预览全文直接交给 `--config`。

## 标定依赖关系

| 哪项发生变化 | 需要复核 | 默认结果文件 |
| --- | --- | --- |
| 头显重置了参考方向或改变了操作者朝向 | VR 水平前向相对机械臂基座 +X 的旋转 | `vr_transform.json` |
| 相机、基座或安装支架移动 | 彩色相机到基座的刚体变换，随后复核桌面 | `cameras.json`，按相机序列号存储 |
| 桌面高度、倾角或基座位置改变 | 基座系平面系数和点云裁剪范围 | `table_plane.json` |

三个文件默认都在 [configs/calibration](../dexmani_real/configs/calibration/)。随仓库提供的数值属于一套具体安装，使用前须在自己的工位确认。先运行下面的预览，检查输出位置、标记尺寸、相机参数和采样条件。

```bash
python scripts/calibrate_vr_heading.py --ref head --print-config
python scripts/calibrate_camera.py --print-config
python scripts/calibrate_table_plane.py --print-config
```

以下流程说明各脚本去掉 `--print-config` 后的行为。**相机外参标定包含机械臂点动，求解合格后会写文件。** 开始前确认现场防护和硬件急停，保留原标定或选择独立输出路径。

### VR 朝向

在串流端打开头部位姿，使用 `--ref head` 时面朝基座 +X。也可以选择 `--ref wrist`，开启右手跟踪，沿 +X 伸直右臂。采样期间保持姿态稳定。检查终端报告的角度离散程度、保留帧数和时间覆盖。

`calibrate_vr_heading.py --output` 指定结果文件。采集和 DAgger 用 `--vr-transform` 读取同一个文件。[朝向估计](../dexmani_real/calibration/vr_heading.py)只校准水平旋转，腕部平移起点在每次建锚时确定。

### 相机外参

[相机标定会话](../dexmani_real/calibration/camera/session.py)连接机械臂和彩色相机，不控制 XHand。将 `DICT_7X7_50` 标记刚性固定在末端，核对 `calibration.hand_eye.marker_id` 与以米计的 `marker_size_m`。采样期间标记与末端之间不能发生相对运动。

在不同位置和旋转轴方向采样。松开点动键，按 `Space` 等待停稳并采样，`Backspace` 撤销，`Enter` 求解。查看位置和旋转残差以及逐组留出误差。质量未通过时可用 `X` 剔除最差样本再补采。重复采集同一朝向无法补足旋转信息。

`--output` 可以指定独立的外参 JSON。后续桌面标定、采集和策略运行都用 `--camera-calibration` 指向它。未指定 `camera.serial` 时，程序要等设备连接后才能确定实际使用哪个条目。

### 桌面平面

先完成相机外参标定。清空桌面，核对 `pointcloud.workspace` 的 XY 范围，按 `Enter` 采集多帧原生深度。[平面拟合](../dexmani_real/calibration/table_plane.py)在基座系下进行。查看内点比例、残差和倾角，确认后输入 `y` 保存。输出路径由 `environment.table_plane_path` 决定，相对路径从项目安装根目录解析。

`environment.workspace` 约束末端运动，`pointcloud.workspace` 只裁剪场景点。调大后者不会放宽运动范围。录制成功也不代表几何信息齐全，缺少外参或所需的桌面参数会限制这份 Raw 能导出的字段。

## 连接前最后一次核对

```bash
python scripts/tools/check_xhand.py --print-config
python scripts/tools/view_realsense.py --cloud processed --print-config
python scripts/keyboard_jog.py --no-hand --print-config
```

去掉预览选项后，手部检查默认只读，`--move` 才执行手势序列。相机预览用 `P` 开关点云、`S` 切换处理前后。键盘点动会控制机械臂，`--no-hand` 只关闭手部连接。点动中 `R` 回位，与示教会话的 `H` 不同。

下一步 · [采集一次抓取](teleoperation.md)
