# 真机实验指南

以下以 `pnp_apple_banana` 为例。除训练外，命令均在 `dexmani_real` 仓库根目录运行。

[采集前](#采集前) · [录制示教](#录制示教) · [查看与回放](#查看与回放) · [导出训练集](#导出训练集) · [触觉数据](#按触点配对导出) · [训练策略](#真机数据训练) · [部署与接管](#部署与接管)

## 采集前

> **操作前请清空机械臂活动空间，确认硬件急停可用。** [键盘点动](keyboard_jog.py)和相机外参标定都会驱动机械臂。`--record none` 只关闭录制，仍会控制真机。
>
> **示教、策略、DAgger 和回放执行期间，XHand 过流只告警。** 收到告警请及时停止并检查。待机、回位、清零、准备和停机期间，过流会锁存故障并请求停止。检查设备后重启会话。

真机键盘操作需要 Linux Xorg 会话。先核对[设备参数](../dexmani_real/configs/presets/devices.yaml)和[实验配置](../dexmani_real/configs/presets/defaults.yaml)。稳定默认值和取值范围见[配置类型](../dexmani_real/configs/real.py)。用一份 `--config 文件路径` 覆盖需要调整的参数，未知键、重复键和非法组合会报错。`--print-config` 只核对静态设置，不读取模型或连接设备。

```bash
python scripts/collect_teleop.py pnp_apple_banana --print-config
```

| 使用场景 | 准备工作 | 命令 |
| --- | --- | --- |
| XHand 右手 | 只读检查关节、电流和指尖状态 | `python scripts/tools/check_xhand.py` |
| VR 示教或接管 | 戴上头显，面朝机器人 +X 方向标定 | `python scripts/calibrate_vr_heading.py` |
| 图像或点云 | 确认视野覆盖操作区域 | `python scripts/tools/view_realsense.py` |
| 场景或物体点云 | 标定相机外参 | `python scripts/calibrate_camera.py` |
| 手动 HOME、场景点云去桌面 | 完成外参标定后，清空桌面再标定 | `python scripts/calibrate_table_plane.py` |

`pointcloud.table_margin_m` 默认为 0.010 m，设为 `null` 关闭去桌面，设为 0 仍按标定平面过滤。**导出点云使用录制时保存的标定。** 如果计划用同一批示教比较 RGB 和点云策略，请在采集前完成点云所需的标定。

拟合桌面前安装 `python -m pip install -e '.[calibration]'`。复用已有标定无需安装。

桌面标定要求视野覆盖足够宽的空桌面，重复拍摄同一窄条无法增加覆盖。写入前核对覆盖范围、残差和倾角。默认阈值仅经合成数据验证。

### 手动 HOME

**先取下手中物体，清空抬升和回位空间，确认硬件急停可用。** 示教、策略及 DAgger 待机按 H，键盘点动和相机标定按 R，回放结束后按 H。只有这些手动回位检查桌面。运行中的遥操作、策略动作、点动与回放均不检查桌面。

- 每次回位读取 `environment.calibration_dir` 下的 `table_plane.json`，核对 `cameras.json` 的外参，无需连接相机。标定缺失、无效或外参变化会拒绝回位。重新标定相机后请重新标定桌面。关闭点云去桌面不会关闭 HOME 检查。
- `environment.home_table_clearance_m` 默认为 0.010 m。先检查手指回位与机械臂整段轨迹。桌面净距不足时，依次试算保持手形沿基座 +Z 抬升 5、10、15 cm，水平偏移不超过 10 mm，抬升段关节限速 10°/s。只有后续路径也通过才会抬臂。臂停稳后手指回位，再按实测手形复核臂回位路径。
- 每段机械臂运动在伺服就绪后，从最新实测关节位置和速度重新规划到预检终点，整段复核通过才下发。指令迟到时不压缩下一步的间隔，超时即停。
- 起点净距为正但低于阈值时仅允许向上脱离，接触、穿透或找不到安全路径时保持停止。出现异常请先检查实际姿态和标定，禁止反复按键强行回位。
- `hand.enabled=false` 时请拆除 XHand 或固定在 HOME 手形。检查仍计入 HOME 手形，无法检测未固定的手指。检查仅覆盖 URDF 碰撞几何与标定平面，不覆盖人员、物体、标定板、线缆或自碰撞。默认净距需结合工位标定误差、跟踪及停止距离实测确认。

### 相机采集

相机按策略和录制的共同需求启动。

| 使用场景 | 实际采集 |
|---|---|
| RGB-D 录制、场景点云或物体跟踪 | RGB 和原生 Z16 深度 |
| RGB 策略且无需 RGB-D 录制 | 仅 RGB |
| 示教且无需 RGB-D 录制 | 不连接相机 |

`--check` 显示预计采集模式。部署时，`run_config.yaml` 的 `effective_parameters.acquisition` 记录实际启用的 `rgb`、`depth` 和触觉通道。

预览取最新帧，采集和标定按顺序读帧。复用彩色或深度帧时保留首次接收时间。相机进程启动限时 15 秒，任一启用通道连续 2 秒没有新帧会报错。

## 录制示教

```bash
python scripts/collect_teleop.py pnp_apple_banana
```

示教、部署和真机回放使用 xArm7 与 XHand。离线查看和导出要求 Raw 包含臂、手和过流记录。相机外参标定会单独禁用 XHand。

示教默认录制 RGB-D 和两路触觉，每轮保存在 `episodes/pnp_apple_banana/episode_<时间戳>/`。`run.output_root` 可替换示教或部署的根目录。

示教、部署和 DAgger 共用单轮时限 `run.max_duration_s`，默认 60 秒，从控制开始计时。录制 `state` 或 `rgbd` 时必须指定有限正数。仅在 `--record none` 时可设为 `"none"` 取消时限。

- `--record state` 不保存图像，仍可录制触觉。
- `--no-tactile` 跳过触觉清零和录制，仍保存关节、电流和告警。策略录制和 DAgger 也支持此选项。

**每轮录制触觉前，保持五指悬空、互不接触。** 五指的合力和分布力都通过清零校验后才开始录制。清零失败、中断或回位后需重新清零。

| 按键 | 操作 |
| --- | --- |
| **B** | 开始一轮。录制触觉且本轮尚未清零时，先自动清零 |
| **T** | 待机时提前清零，仅对下一轮有效 |
| **S** 或 **C** | 停止并保存本轮。清零期间可按 **S** 中断 |
| **D** | 停止并丢弃本轮 |
| **空格** | 暂停人工跟随，保持稳定后按 **V** 恢复 |
| **H** | 待机时回到初始姿态 |
| **Q** | 退出会话 |
| **Esc** | 软件急停 |

停机时会核对机械臂 STOP 状态，重新使能前还要以连续反馈确认停稳。XHand 已锁存故障时不再发送新的手部保持指令，仍会等待机械臂停止确认。若停止未确认，请先检查设备状态、现场和通信。软件停止不能替代硬件急停。

保存本轮时，提交故障写入 `episode.json` 的 `submission_failures`。丢弃已开始的录制时，若发生提交故障，会在录制目录旁保留 `episode_*.submission-failures.json`。独立的 XHand 保持按 `hand_request_id` 追溯。`hand_submission_unknown` 为真时，实际写入结果尚未确认，请检查设备状态，避免重复下发。

**用于训练的纯 VR 示教应保持连续。** 中途按空格暂停跟随会导致整轮无法通过导出验收。

### 遥操作跟随与调参

默认示教 16 Hz，DAgger 接管沿用策略频率。启动时以实测末端位姿建锚，手腕沿标定后的基座轴平移 10 cm，末端目标移动 7 cm，转角按 1:1 映射。触及工作区边界时扣除越界量，回撤即可离开边界。

腕部位置、旋转和各指关节分别按残差调整平滑强度。静止时抖动可降低最低截止频率，快速移动时滞后可提高对应的 `beta`。每次只调一项，用同样的慢移、转腕和捏合动作复测。

| 调节对象 | [默认配置](../dexmani_real/configs/presets/defaults.yaml) | 残差单位 |
| --- | --- | --- |
| 腕部 | `teleop.wrist_min_cutoff_hz`、`wrist_position_beta_hz_per_m`、`wrist_rotation_beta_hz_per_rad` | m、rad |
| 手指 | `hand_retargeting.min_cutoff_hz`、`beta_hz_per_rad` | 同指最大关节角差，rad |

手指从上次完整提交的目标出发，按 SDK 回执后的可用时间限速。手形映射由开始跟随的方式决定。

- **开始示教**时，DexPilot 跟随绝对手形。拇指与其他指尖的原始间距低于 30 mm 时进入捏合投影，高于 50 mm 时退出。
- **按 V 恢复或接管**时，首拍保持实测抓握。随后按掌系指尖相对起点的位移跟随，每拍求一次带阻尼的手指 IK，跨过捏合阈值也不会切换投影。`hand_retargeting.grip_weight_m_per_rad` 越大，越倾向保持初始抓握，默认 0.01。

示教、接管、键盘点动和 `action_ee` 共用机械臂 IK。默认关节目标速度上限 90°/s，每步最多 6°，提交间隔不足一拍时步长相应缩短。所有位置目标共用 100 Hz Ruckig 伺服。

示教、接管和点动使用 `ik.singularity_threshold`（默认 0.06），末端策略和末端回放使用 `ik.action_ee_singularity_threshold`（默认 0.05）。单关节跟踪饱和时其余关节仍可跟随。整步 FK 验收失败时可在同拍复核半步。关节策略与关节回放跳过 IK。

末端位于名义工作区外、仍在允许的容差内时，可保持或逐拍回撤。工作区内单面贴边且切向运动停滞时允许一次向内微调，指令 FK 相对边界最多内移 0.1 mm，纯平移姿态误差最多 0.05°。这些是指令限制，实测误差取决于设备。

## 查看与回放

将 `EPISODE` 设为单轮 Raw 目录。用 `--info` 查看控制频率、录制通道、结束原因、过流告警和候选回放片段，去掉该选项可打开可视化窗口。

```bash
python scripts/visualize_episode.py "$EPISODE" --info
python scripts/visualize_episode.py "$EPISODE"
python scripts/replay_episode.py "$EPISODE" --segment 0
python scripts/replay_episode.py "$EPISODE" --segment 0 --action-key action_ee
```

片段从 0 编号。也可用 `--rows START STOP` 选取同一片段内的连续区间，包含起点、不含终点。两种回放都直接读取 Raw，沿用录制频率和通过回执检查的手指关节目标，无需导出 Zarr。

- 默认 `action` 逐拍下发原始机械臂关节目标。
- `--action-key action_ee` 从同一批关节目标生成与训练一致的基座系位置和 6D 旋转。预检使用录制时的控制反馈，按末端策略的 IK 逐拍试算，需安装 `.[control]` 依赖。

两种模式都用首行的 19 个关节检查起姿。末端模式从当前实测起步，后续以最近一次完整提交为参考，结合实时反馈重新求解。冗余关节可能采用不同姿态。

按 Raw 行号和录制周期排期，求解与臂手提交都计入当拍。关节限速以实际发布和写入时刻为准。求解失败、剩余时间不足或提交未确认时中止回放，不跳行、不补发。

过流告警不会切断已确认的连续动作。预检会提示整轮 Raw 中的告警次数，回放前请核对所选片段和保持期间的告警。

**回放默认只做离线预检。** 加上 `--execute` 会连接真机，起始姿态检查通过后直接回放，无需按 **B**。从通过起始姿态检查到末行驻留结束，过流只告警。收到停止请求或异常退出时立即结束该窗口。

## 导出训练集

首次导出双动作标签、手部点云或触点坐标前安装正运动学依赖 `python -m pip install -e '.[geometry]'`。

**RGB 和点云分别导出。** RGB 按彩色帧对齐，场景点云按 RGB-D 帧对齐，物体点云按跟踪使用的相机帧对齐。因此同一控制拍可能对应不同的关节状态。对齐方式相同的模型可复用同一份 Zarr。

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --preset rgb --output datasets/pnp_rgb.zarr
python scripts/export_zarr.py episodes/pnp_apple_banana --preset cloud --output datasets/pnp_cloud.zarr
```

输入可为单轮 Raw 目录或直接包含多轮录制的目录。输出须为新目录。四种预设都包含 `joint_state`。

| `--preset` | 额外观测 | 动作 | 所需数据 |
|---|---|---|---|
| `rgb` | 彩色图像 | `action`、`action_ee` | RGB-D 录制 |
| `cloud`（默认） | 场景点云 | `action`、`action_ee` | RGB-D、外参，默认还需桌面标定 |
| `hoi` | 手部和物体点云 | `action` | RGB-D、外参、[物体模板](../third_party/cordvip_geometry/README.md#准备网格与模板)及在线跟踪结果或[离线标注](hoi/annotate_episodes.py) |
| `tactile` | 指尖合力、触点坐标和分布力 | `action` | 启用触觉的 `state` 或 `rgbd` 录制 |

两种动作标签来自同一批通过回执检查的提交目标，到位以实测反馈为准。`action` 是 19 维臂手关节角（rad）。`action_ee` 通过正运动学计算，包含基座系末端位置（m）、旋转矩阵前两列和 12 维手部关节角（rad），共 21 维。

自定义预设在同一份 YAML 中命名，字段不能重复，名称不能覆盖基础预设。例如将下列内容保存为 `experiment.yaml`。

```yaml
export:
  presets:
    rgb_tactile: [joint_state, rgb, finger_tactile_force, taxel_xyz, taxel_tactile_force, action, action_ee]
    current: [joint_state, hand_current_ma, action]
```

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --config experiment.yaml --preset rgb_tactile --output datasets/contact.zarr
```

### 数据布局与时间对齐

Raw 按设备原始频率保存样本。Zarr 的 `data/<字段>` 每行对应一个控制拍，训练时再按轮次边界组装观测历史和动作窗口。

- `data.h5` 的 `meta` 组属性 `camera_snapshot` 保存 JSON 相机快照，纯状态录制显式写入 `null`。`hoi.h5` 的同名根属性和相机帧时序须与对应 Raw 一致。
- `control/ticks.control_arm_sequence` 记录控制拍使用的臂反馈。`control/commands.arm_feedback_sequence` 和 `arm_feedback_ns` 记录提交前复核实际使用的反馈。IK 求解期间可能收到新帧，两个序号可以不同。
- Zarr 的 `data_processing.alignment.feedback_check` 为 `publication_and_confirmation`。机械臂求解和提交复核所用的反馈须在目标发布时有效，手部反馈须在手部确认时仍有效。回放和训练导出共用这项验收。
- 部署沿用训练时的图像时效限制 `data_processing.alignment.image_max_age_s`。只用物体点云时按跟踪时限验收，同时导出图像时取两个时限中更短的一个。
- 手部和物体点云的 `template_sha256` 标识模板内容与点序。训练与部署使用同一份模板。归档物体模板时一起保留匹配的跟踪网格和纹理。
- 更换物体网格或采样参数时，在新目录[准备模板并更新标注](../third_party/cordvip_geometry/README.md#准备网格与模板)，部署时设置 `environment.hoi_task_dir`。新手部模板用 `environment.hand_template_dir` 指向独立目录。

每拍先冻结各设备的最新可见序号，再取截止时间。关节在可见样本之间插值，禁止外推。相机选择最近有效帧，HOI 使用产生跟踪结果的帧。电流和触觉取参考时刻及之前的最近手部反馈。逐指触觉可能沿用更早的采样。

以 `dexmani_policy` 的 DP 和 DP3 为例，末帧观测与同拍动作在训练窗口中的索引都是 `n_obs_steps - 1`（从 0 开始）。当观测为 `[t-1, t]` 时，训练动作序列从 `t-1` 开始，部署接口返回的预测从 `t` 开始。轮首历史不足时重复本轮首帧。异步执行时由调度器处理推理延迟，导出时无需平移动作标签。

| Zarr 路径 | 含义 |
| --- | --- |
| `meta/episode_ends` | 每轮结束位置，不含该行。根属性 `episodes` 中的 `episode_id` 和 `raw_range` 可定位原始片段 |
| `meta/cutoff_ns` | 该拍可见性截止时间 |
| `meta/reference_ns` | 参与对齐的各路最新可用来源时间的最小值 |
| `meta/source_ns` | 实际使用的最早来源时间，含插值左端点和逐指采样 |
| `meta/image_sequence` | 选中的相机样本序号 |
| `meta/hand_sample_sequence` | 电流或触觉实际使用的手部反馈序号，可能早于该拍冻结序号 |
| `meta/tactile_{aggregate,dense}_timestamp_ns` | 合力或分布力逐指采样时间，形状为 `[T, 5]` |

时间使用主机单调时钟，单位为纳秒。仅导出动作和固定标定时跳过对齐。序号和触觉时间列随对应模态写入。用以下命令查看数据字段、轮次来源和帧数。

```bash
python scripts/visualize_episode.py datasets/pnp_rgb.zarr --info --episode-index 0
```

### 监督来源与验收

- `--supervision human`（默认）选取人工示教和 DAgger 的人工纠正段。DAgger 无人工动作时跳过该轮，有多段人工动作时拒绝整轮。
- `--supervision policy` 只选自主执行录制，不提取 DAgger 中的策略动作。
- 每轮最多导出一个连续段。漏拍、异常结束、动作提交不完整或所选观测无效会导致整轮拒绝。原因和可定位的拍号见 Zarr 目录内的 `export_report.json`。
- 指定来源未通过验收或没有可用轮次时，不发布 Zarr。每次失败的报告单独保存在输出目录旁的 `<输出目录名>.failed-<ID>.json`，终端会显示路径。
- 跨模态对照要核对 `episode_id` 和 `raw_range`。各模态可能拒收不同轮次，仅使用相同随机种子无法保证样本相同。

批量导出用 `export.sessions` 指定目录，可省略命令行输入目录。若两者都提供，则合并来源。下面的 `include` 指定必须通过验收的来源名，`holdout` 按已有 Zarr 中的 `episode_id` 排除留出样本。两项都可省略，路径和轮次名按实际录制替换。

```yaml
export:
  sessions:
    demo: episodes/pnp_apple_banana
    correction: rollouts/session_001
  include: [demo/episode_001, correction/episode_002]
  holdout: datasets/holdout.zarr
```

```bash
python scripts/export_zarr.py --config experiment.yaml --preset cloud --output datasets/pnp_combined.zarr
```

### 按触点配对导出

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --preset tactile --output datasets/pnp_tactile.zarr
python scripts/visualize_episode.py datasets/pnp_tactile.zarr --episode-index 0
```

Raw 保留每次手部反馈，适合排查短暂接触。Zarr 按控制拍对齐，触点坐标按每指分布力的采样时刻计算。查看触觉 Zarr 时会检查所选片段的手部序号和逐指时间，要求 `source_ns ≤ 逐指采样时间 ≤ reference_ns ≤ cutoff_ns`。`--info` 检查所选整轮。

| 字段 | 含义 |
| --- | --- |
| `finger_tactile_force` | 每指三轴合力（N） |
| `taxel_tactile_force` | 每指 120 个触点的局部三轴读数（去偏后的 SDK 计数）。各点坐标轴不同，不能直接相加求合力。 |
| `taxel_xyz` | 触点在 xArm 基座系中的坐标（m），与分布力逐点对应 |

坐标和分布力的形状均为 `[T, 5, 120, 3]`，手指按拇指到小指排列。查看器中红色表示未接触，蓝色表示接触。YAML 中的 `viewer.contact_threshold` 只调整显示阈值，默认 5 个 SDK 计数。`viewer.max_frames` 限制预览拍数，默认显示全部。Raw 热力图中的灰色表示该指本次未更新。

## 真机数据训练

在 `dexmani_policy` 仓库根目录运行。任务名须与录制时一致。以下路径假定两个仓库位于同一目录下。

```bash
python -m dexmani_policy.train --config-name dp platform=dexmani_real task_name=pnp_apple_banana \
  zarr_path=../dexmani_real/datasets/pnp_rgb.zarr
python -m dexmani_policy.train --config-name dp3 platform=dexmani_real task_name=pnp_apple_banana \
  zarr_path=../dexmani_real/datasets/pnp_cloud.zarr
```

动作对照复用同一份 Zarr。在以上命令中加 `action_key=action_ee` 切换到末端动作，默认是 `action`。DP、DP3、ManiFlow 和 SemGeoFlow 支持两种表示，CordViP 用 `hoi` 预设和关节动作。

当前策略不使用触觉或电流，可直接读取含这些额外字段的 Zarr。`dataset.val_episodes` 只预留数据，不计算验证指标。

GAP、VO-DP 和 R3DP 可复用原分辨率 RGB 数据，训练前按 Policy 仓库的 `data/README.md` 提取视觉特征。

## 部署与接管

在 `dexmani_real` 仓库运行以下命令，确保能导入 `dexmani_policy`。将 `POLICY` 设为可信的训练目录或模型文件。策略需包含 RGB、场景点云或物体点云。物体模板默认位于 `assets/pointcloud_template/object/<检查点任务名>`，可用 `environment.hoi_task_dir` 指定任务目录。

部署按检查点的 `action_key` 解码。可在 `run_config.yaml` 的 `effective_parameters.policy.action_key` 核对实际动作表示。

```bash
python scripts/run_policy.py "$POLICY" --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

`--check` 核对输入和预处理，用合成观测试跑推理。对 `action_ee`，逐步解码整个预测窗口的 6D 旋转。RTC 同时检查普通和条件预测。预检不连接设备，不求解每步 IK，也不评估任务成功率或真机控制时延。

控制频率、观测历史和动作布局来自检查点，接管沿用同一时钟。`run.num_episodes` 只限制策略或 DAgger 已启动的轮数。[单轮时限](#录制示教)与示教共用。

仅修改 `execution.mode` 即可切换推理方式。例如将下面内容保存为 `experiment.yaml`。

```yaml
execution:
  mode: rtc
```

| 模式 | 默认提前预取步数 | 默认 RTC 引导上限 |
|---|---|---|
| `sync`（默认） | 无 | 无 |
| `async` | 1 | 无 |
| `rtc` | 1 | 10.0 |

在 `execution` 中按需覆盖 `prefetch_steps`、`rtc_guidance_cap`，超出动作窗口会在预检时报错。`device`、`seed`、`action_steps` 和 `inference_steps` 也属于 `execution`，后两项默认沿用检查点。

```bash
python scripts/run_policy.py "$POLICY" --config experiment.yaml --check
```

确认工位就绪后，选一条命令去掉 `--check` 运行，按 **B** 开始。

- **自主执行**默认不录制。需要保存数据时加 `--record rgbd`。
- **DAgger** 默认录制 RGB-D，也可用 `--record state`，不允许关闭录制。按 **V** 接管，人工跟随时再按 **V** 交还策略。若用于训练，每轮只做一次连续纠正。

接管和交还时先进入保持，清除旧预测和 IK 参考。接管时保持手腕、手指稳定，等臂手实测停稳至少 0.30 秒。系统用同一份臂手反馈建立腕部和抓握参考，首拍完整提交后才切换控制权。交还后用新观测重新推理。

执行结果保存在 `rollouts/session_*/session_result.json`。保存 Raw 的轮次由会话结果指向 `episode.json`。未保存 Raw 时可直接在会话结果中查看提交故障。
