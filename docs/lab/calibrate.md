# 工位验收与标定

先按[环境配置](../setup.md)创建 `workcell.yaml`。本页命令会打开真实设备，其中点动、手势测试和手眼标定能产生运动。每项单独运行，退出后再启动下一个程序，避免争用设备。

## 先核对设备和操作范围

按工位规程与对应机型的 [UFACTORY xArm 硬件手册](https://www.ufactory.cc/wp-content/uploads/2025/05/xArm_Hardware_Manual1305_V2.6.0-1.pdf#page=6)检查安装、负载、运动空间和硬件急停。`Esc` 依赖键盘监听、进程与通信链路，只能作为软件停止请求。

| 检查项 | 配置和单位 | 容易混淆的地方 |
| --- | --- | --- |
| 机械臂与末端工具 | `arm.ip`、`tcp_load_mass_kg`、`tcp_load_cog_mm` | 质心用毫米。换装手、夹具或标记后需复核实际负载。 |
| 初始姿态 | `arm.home_qpos` 为 7 个弧度值，`hand.home_qpos_deg` 为 SDK 顺序的 12 个角度值 | 手部 `qpos_min_rad` 等操作限位用弧度。回位前检查整段运动路径。 |
| 末端与场景 | `environment.workspace` 和 `pointcloud.workspace` 均按基座系 `[xmin, ymin, zmin, xmax, ymax, zmax]` 填米值 | 前者用于末端范围，后者只裁剪场景点。两者都无法描述所有连杆与障碍物。 |
| 相机身份 | `camera.serial` 建议填写实际序列号字符串 | 外参按序列号读取。相机移动后即使序列号相同也要重做标定。 |

## 分别验证三个设备

**XHand**　读取关节角和触觉峰值。核对串口、指序与无接触读数。只有明确要做动作测试时才加 `--move`，它会依次执行 HOME、握拳、张掌、V、OK 和 HOME。

```bash
python scripts/tools/check_xhand.py --config workcell.yaml
```

**RealSense**　先看彩色与深度画面能否稳定更新。`Q` 或 `Esc` 退出预览。点云显示需要外参，留到标定后再开。

```bash
python scripts/tools/view_realsense.py --config workcell.yaml
```

**机械臂**　以下点动命令会控制真机。仅调试机械臂时，将 `workcell.yaml` 复制为 `arm_only.yaml`，在副本中将 `hand.enabled` 设为 `false`。`W/S`、`D/A`、`↑/↓` 依次控制 X、Y、Z，`←/→`、`I/K`、`J/L` 控制旋转。松键减速保持，`R` 回位，`Q` 退出。遇到拒解会结束点动会话。

```bash
python scripts/keyboard_jog.py --config arm_only.yaml
```

## 依次建立需要的坐标变换

三份结果都写入 `environment.calibration_dir`。VR 示教需要朝向。场景点云需要相机外参，默认的去桌面处理还需要平面。下面的数值取自[标定预设](../../dexmani_real/configs/presets/defaults.yaml)，实际以工位配置为准。

### 1. 固定相机到基座

固定外部相机，把 ArUco 标记刚性固定在末端，实测标记边长。默认字典 `DICT_7X7_50`、ID 1、边长 0.0982 m。脚本内置机械臂点动，禁用 XHand 控制。

```bash
python scripts/calibrate_camera.py --config workcell.yaml
```

1. 在视野内改变末端位置和旋转轴，松键并停稳后按空格。每组采 5 帧，至少 4 帧有效。
2. 收集至少 10 组有效姿态。`Backspace` 撤回上一组，`Enter` 求解。旋转轴过于接近时需要补采其他方向。
3. 位置与旋转 RMS 阈值分别为 5 mm、3°。残差超标可按 `X` 移除最差样本后补采。通过后自动更新 `cameras.json` 中该序列号的 `T_base_from_camera`，方向为彩色相机系到基座系。

### 2. 桌面平面

清空桌面。确认 `pointcloud.workspace` 的 XY 投影覆盖要拟合的区域。脚本使用已标定的外参，只按 XY 裁剪，避免用场景的 Z 下界误删桌面。

```bash
python scripts/calibrate_table_plane.py --config workcell.yaml
```

按 Enter 采集 30 个不同编号的原生深度帧。检查平面方程、内点比例、残差和倾角，输入 `y` 才写入 `table_plane.json`。重新打开相机预览，用 `P` 显示点云，`S` 切换原始与处理结果。放入方块，检查去桌面后方块是否仍完整。只有外参时先按 `S` 选原始模式，再按 `P`。

### 3. VR 朝向

启动 HTS 追踪。`head` 模式面朝机械臂基座的 +X 方向，或改用 `--ref wrist`，伸直右臂指向 +X。

```bash
python scripts/calibrate_vr_heading.py --config workcell.yaml --ref head
```

收到有效姿态后预留 6 秒准备，随后保持静止 10 秒。朝向标准差上限为 2°。通过后保存 `vr_transform.json`。VR 重新设置空间朝向后需复核。

[录制一轮示教](teleop.md) · [实验手册](../README.md)
