# 工位标定

[返回首页](../README.md) · [准备运行环境](environment.md) · [开始示教](operation.md)

目标是让操作者的前方、相机里的物体和机器人末端使用同一个基座坐标系。先选本次实验需要的标定，再连接设备。下面的命令假设已有 [workcell.yaml](environment.md)。

| 用途 | 需要的结果 | 何时重新核对 |
| --- | --- | --- |
| VR 示教、DAgger 接管 | VR 水平朝向 `theta_deg` | 头显重新定向、操作者朝向改变 |
| 将相机点变换到基座系 | 彩色相机到基座的 `T_base_from_camera` | 相机或机器人底座移动、相机更换 |
| 场景点云去桌面 | 基座系向上法向量和桌面高度 | 桌面变动、外参更新 |

默认文件在 [configs/calibration](../dexmani_real/configs/calibration/) 下。仓库中已有数值只能说明文件可用，不能证明与当前工位一致。保留每次实验实际使用的 YAML 和标定文件副本。

## 1. 先核实硬件，再打开控制进程

由受训人员按对应型号的设备手册检查安装、负载和急停。核查人员位置、工具运动范围、线缆和被抓物的支撑。控制箱急停与键盘事件有不同的作用路径，详见 [UFACTORY xArm 1305 硬件手册](https://www.ufactory.cc/wp-content/uploads/2025/05/xArm_Hardware_Manual1305_V2.6.0-1.pdf#page=6)。

- 检查 `arm.ip`、`arm.tcp_load_mass_kg`、`arm.tcp_load_cog_mm` 和 `arm.home_qpos`。质心用毫米，HOME 臂关节角用弧度。示例负载不一定适用于你的末端。
- [机械臂模型](../dexmani_real/kinematics/robot_model.py)的限位针对本项目的 XS1305。更换型号时先核对模型、安装变换和关节限位。`environment.workspace` 约束基座系末端，`pointcloud.workspace` 用于裁剪场景。
- 核实 `hand.comm_type`、`device_name`、`baudrate` 和 `device_id`。右手 12 维数组按 SDK 顺序填写，`home_qpos_deg` 用度，`qpos_min_rad` 用弧度。
- 同一设备只保留当前操作需要的进程。结束相机预览后再做标定或录制。

## 2. 分别看通道

下面两条命令连接设备。第一条打印关节角和触觉状态，第二条打开相机预览。

```bash
python scripts/tools/check_xhand.py --config workcell.yaml --finger-id 2
python scripts/tools/view_realsense.py --config workcell.yaml
```

`--finger-id` 选末关节板，拇指到小指依次是 `2、5、7、9、11`。先检查手形与打印角度是否相符，合力和分布力分别有哪些手指可用。**加 `--move` 会实际执行 HOME、握拳、张掌、V、OK、HOME 整套手势。** `--finger-id` 只筛选显示内容。

预览窗口按 `Q` 或 `Esc` 退出。完成外参后可按 `P` 打开点云，`S` 在原始和处理后点云之间切换。直接进入处理模式可用 `--cloud processed`，默认去桌面还需要平面标定。

## 3. 点动和相机外参

**以下入口会连接并控制机械臂。** 点动时先确认按键焦点和可用的急停。全局监听可在其他窗口收到按键。`--no-hand` 会跳过手部设备连接，实际安装的末端仍占据空间。

```bash
python scripts/keyboard_jog.py --config workcell.yaml --no-hand
```

| 正向 / 反向 | 基座系增量 |
| --- | --- |
| `W` / `S`、`D` / `A`、`↑` / `↓` | X、Y、Z 平移 |
| `←` / `→`、`I` / `K`、`J` / `L` | 绕 X、Y、Z 旋转 |

松开运动键请求减速保持。`R` 请求 HOME，启用手时先手后臂。`Q` 退出，`Esc` 请求急停。若触发跟踪保护，松键并确认停稳，再决定是否继续。[点动实现](../dexmani_real/teleoperators/keyboard.py)

### 固定相机，标记随末端移动

```bash
python scripts/calibrate_camera.py --config workcell.yaml
```

此入口自带机械臂点动，禁用 XHand 控制。将 ArUco 标记刚性固定在末端，确保采样时标记与末端的相对姿态不变。核对字典 `7x7_50`、默认 ID `1` 和实际边长。默认 `calibration.hand_eye.marker_size_m` 为 `0.0982`。

1. 在预览中确认目标 ID，松开点动键，停稳后按空格采一组样本。默认每组 5 帧，至少 4 帧检出。
2. 改变旋转轴、角度和观察位置，默认至少收集 10 组。只平移或始终绕一根轴旋转会缺少求解所需的姿态变化。
3. 按 `Enter` 求解。默认闭环位置与旋转 RMS 门限为 5 mm 和 3°。`Backspace` 撤销上一组，`X` 剔除已评估的最差样本。检查模糊、反光和标记松动后再补采。
4. 合格时程序会按相机序列号更新 `cameras.json`。要保留其他版本，在启动前用 `--output` 指定新文件，后续相机命令用 `--camera-calibration` 指向它。

[采样与闭环残差](../dexmani_real/calibration/camera/session.py) · [外参加载与保存](../dexmani_real/geometry/calibration.py)

## 4. 从空桌面拟合平面

```bash
python scripts/calibrate_table_plane.py --config workcell.yaml
```

清空桌面后按 `Enter`。程序默认收集 30 个不同的深度帧，在点云工作空间的 XY 范围内拟合 `ax + by + cz + d = 0`。看内点比例、残差、倾角和推算高度是否符合工位，再输入 `y` 保存。

保存位置由 `environment.table_plane_path` 控制，相对路径按项目安装根目录解析。去桌面默认开启。若实验明确保留桌面，设 `pointcloud.remove_table: false`，并让训练和部署保持一致。用[相机预览](../dexmani_real/ui/realsense.py)比较去桌面前后，检查低矮物体是否也被滤掉。

## 5. 对齐 VR 水平朝向

```bash
python scripts/calibrate_vr_heading.py --config workcell.yaml --ref head
```

启动 HTS 追踪，面向机器人基座的 +X 方向。若使用 `--ref wrist`，伸直右臂指向 +X。默认收到有效姿态后准备 6 秒，再静止采样 10 秒。检查采用帧数和角度标准差，默认上限为 2°。

合格后 [标定程序](../dexmani_real/calibration/vr_heading.py) 写入 `vr_transform.json`。如果使用 `--output` 另存，示教和 DAgger 都需传同一份 `--vr-transform`。首次跟随时用小幅运动核对方向，方向异常就停止并重新检查坐标与标定。
