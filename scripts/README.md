# 真机实验指南

以下以 `pnp_apple_banana` 为例。除训练外，命令均在 `dexmani_real` 仓库根目录运行。

[采集前](#采集前) · [录制示教](#录制示教) · [查看与回放](#查看与回放) · [导出训练集](#导出训练集) · [触觉数据](#按触点配对导出) · [训练策略](#真机数据训练) · [部署与接管](#部署与接管) · [Python 入口](#python-入口)

## 采集前

> **操作前请清空机械臂活动空间，确认硬件急停可用。** [键盘点动](keyboard_jog.py)和相机外参标定都会驱动机械臂。`--record none` 只关闭录制，仍会控制真机。
>
> **示教、策略执行和 DAgger 运行期间，XHand 过流只告警。** 收到告警请及时停止并检查。待机、回位、清零和回放期间，过流会触发停止请求。

真机键盘操作需要 Linux Xorg 会话。先核对[设备参数](../dexmani_real/configs/presets/devices.yaml)和[实验配置](../dexmani_real/configs/presets/defaults.yaml)。可用 `--config 文件路径` 覆盖参数，加 `--print-config` 离线查看生效配置。

```bash
python scripts/collect_teleop.py pnp_apple_banana --print-config
```

| 使用场景 | 准备工作 | 命令 |
| --- | --- | --- |
| XHand 右手 | 只读检查关节、电流和指尖状态 | `python scripts/tools/check_xhand.py` |
| VR 示教或接管 | 标定 VR 朝向 | `python scripts/calibrate_vr_heading.py` |
| 图像或点云 | 确认视野覆盖操作区域 | `python scripts/tools/view_realsense.py` |
| 场景或物体点云 | 标定相机外参 | `python scripts/calibrate_camera.py` |
| 场景点云去桌面（默认） | 完成外参标定后，清空桌面再标定 | `python scripts/calibrate_table_plane.py` |

**导出点云使用录制时保存的标定。** 如果计划用同一批示教比较 RGB 和点云策略，请在采集前完成点云所需的标定。

拟合桌面前安装 `python -m pip install -e '.[calibration]'`。复用现有标定无需安装该依赖。标定和场景点云共用 3×3 深度过滤，按有效邻点数和邻域深度极差筛选。桌面用固定种子的 RANSAC 按高度残差拟合，再按正交距离验收。

标定时让相机看到工作区内足够宽的空桌面。候选三点和最终内点的 XY 短主轴标准差都须达到 `calibration.table_plane.min_xy_std_m`，默认 0.030 m。该值衡量平面覆盖范围，重复拍摄同一窄条不能提高覆盖。写入前请根据工位检查终端输出的覆盖、残差和倾角。默认阈值仅经合成数据验证。

### 相机采集

单台 RealSense 按录制和策略的共同需求启动。`--record state` 和 `--record none` 只影响保存内容，策略仍可使用相机。多项需求同时存在时，按下表从上往下选第一项。

| 需求 | `camera_output` | 相机行为 |
| --- | --- | --- |
| RGB-D 录制、场景点云或物体跟踪 | `images` | 采集 RGB 和原生 Z16 深度 |
| RGB 策略 | `images` | 仅采彩色图像 |
| 仅复现训练时的相机时钟 | `clock` | 按训练配置开 RGB 或 RGB-D 流，共享内存只存时间戳和帧号 |
| 只用相机内外参 | `snapshot` | 查询彩色流参数后退出，不开流 |
| 无以上需求 | `off` | 不连接相机 |

`--check` 显示计划使用的输出模式和物理流。部署时，`run_config.yaml` 的 `effective_parameters.acquisition` 记录 `camera_output` 和实际启用的 `rgb`、`depth`。

采集和标定取样按顺序读帧，队列满 3 组时淘汰最旧的一组。预览直接取最新帧。彩色或深度帧复用时保留该通道首次接收时间。相机进程启动限时 15 秒。首次读帧等待上限为 2 秒，之后任一启用通道连续 2 秒没有新帧会报错。

## 录制示教

```bash
python scripts/collect_teleop.py pnp_apple_banana
```

每轮保存到 `episodes/pnp_apple_banana/episode_<时间戳>/`。默认录制 RGB-D 和两路触觉。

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

机械臂停止时会核对控制器 STOP 状态，重新使能前还要以连续反馈确认停稳。若停止未确认，请先检查设备状态、现场和通信。软件停止不能替代硬件急停。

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

示教、接管、键盘点动和 `action_ee` 共用机械臂 IK。平移和转动分别按基座轴约束每拍的线性化增量，减少直移时的倾斜和转腕时的位置漂移。接近工作区边界或达到关节限速时，末端可能暂时落后。关节目标速度上限 90°/s，每步最多 6°，实际间隔不足一拍时相应缩短。所有位置目标共用 100 Hz Ruckig 伺服，保持时各轴独立制动。

## 查看与回放

将 `EPISODE` 设为单轮 Raw 目录。用 `--info` 查看采样频率、RGB 和深度帧复用率、过流告警、触觉清零残差和候选回放片段，去掉该选项可打开可视化窗口。

```bash
python scripts/visualize_episode.py "$EPISODE" --info
python scripts/visualize_episode.py "$EPISODE"
python scripts/replay_episode.py "$EPISODE" --segment 0
```

片段从 0 编号。也可用 `--rows START STOP` 选取同一片段内的连续区间，包含起点、不含终点。回放前请检查整段告警，尤其是保持目标期间发生的过流。

**回放默认只做离线预检。** 加上 `--execute` 会连接真机，起始姿态检查通过后直接回放，无需按 **B**。

## 导出训练集

**RGB 和点云分别导出。** RGB 按彩色帧对齐，场景点云按 RGB-D 帧对齐，物体点云按跟踪使用的相机帧对齐。因此同一控制拍可能对应不同的关节状态。对齐方式相同的模型可复用同一份 Zarr。

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --preset rgb --output datasets/pnp_rgb.zarr
python scripts/export_zarr.py episodes/pnp_apple_banana --preset cloud --output datasets/pnp_cloud.zarr
```

输入可为单轮 Raw 目录或直接包含多轮录制的目录。输出须为新目录。各预设都包含臂手关节状态 `joint_state` 和动作 `action`，需要录制 XHand。

| `--preset` | 额外观测 | 所需数据 |
| --- | --- | --- |
| `rgb` | 彩色图像 | RGB-D 录制 |
| `cloud`（默认） | 场景点云 | RGB-D、相机外参，默认还需桌面标定 |
| `hoi` | 手部和物体点云 | RGB-D、相机外参、[物体模板](../third_party/cordvip_geometry/README.md#准备网格与模板)及在线跟踪结果或[离线标注](hoi/annotate_episodes.py) |
| `tactile` | 指尖合力、触点坐标和分布力 | 启用触觉的 `state` 或 `rgbd` 录制 |

前三种预设可加 `--with-tactile` 追加合力和分布力。需要自选字段时，用 `--fields` 替代预设，例如 `--fields joint_state hand_current_ma action`。

动作标签取自通过回执检查的提交目标，是否到位以实测反馈为准。默认 `action` 是 19 维臂手关节角（rad）。也可选 `action_ee`，包含基座系末端位置（m）、6D 旋转和 12 维手部关节角（rad）。

### 数据布局与时间对齐

Raw 按设备原始频率保存样本。Zarr 的 `data/<字段>` 每行对应一个控制拍，训练时再按轮次边界组装观测历史和动作窗口。

- `data.h5` 的 `meta` 组属性 `camera_snapshot` 保存 JSON 相机快照，纯状态录制显式写入 `null`。`hoi.h5` 的同名根属性和相机帧时序须与对应 Raw 一致。
- Zarr 的 `data_processing.alignment.feedback_check` 为 `publication_and_confirmation`。机械臂求解和提交复核所用的反馈须在目标发布时有效，手部反馈须在手部确认时仍有效。回放和训练导出共用这项验收。
- 使用相机时钟的训练会从原始 Zarr 的 `rgb`、`depth` 或 `point_cloud` 读取 `max_age_s`，将它保存到训练配置的 `data_processing.alignment.image_max_age_s`。模型省略图像列后仍沿用该限制。纯物体跟踪时此项为 `null`，只应用跟踪时限。跟踪与图像同时导出时取两者中更短的时限。
- 手部和物体点云的 `template_sha256` 标识模板内容与点序。运行 `python scripts/hoi/prepare_task.py "$TASK_DIR"` 一次生成跟踪网格和物体模板。`tracking_config.mesh_sha256` 按物体记录跟踪网格摘要。更换网格或外部纹理后重新准备任务，并按[标注说明](../third_party/cordvip_geometry/README.md#离线标注与导出)重算受影响的标注。
- 复现实验时保留训练使用的手部模板。随包的 `hand_1024.npz` 由早期采样器生成，当前 Trimesh 采样器即便使用相同种子和点数也会产生不同的点。生成新模板时，将 `environment.hand_template_dir` 设为独立目录，导出与部署使用同一份模板。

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

时间使用主机单调时钟，单位为纳秒。仅导出动作和固定标定时跳过对齐。序号和触觉时间列随对应模态写入。用以下命令查看指定轮次的 P50、P95 及相邻控制拍复用比例。

```bash
python scripts/visualize_episode.py datasets/pnp_rgb.zarr --info --episode-index 0
```

### 监督来源与验收

- `--supervision human`（默认）选取人工示教和 DAgger 的人工纠正段。DAgger 无人工动作时跳过该轮，有多段人工动作时拒绝整轮。
- `--supervision policy` 只选自主执行录制，不提取 DAgger 中的策略动作。
- 每轮最多导出一个连续段。漏拍、异常结束、动作提交不完整或所选观测无效会导致整轮拒绝。原因和可定位的拍号见 `<输出目录名>.export_report.json`。
- 用 `--include` 指定必须通过验收的来源。跨数据集排除同一批留出样本时，用 `--holdout 留出集.zarr`。

### 按触点配对导出

```bash
python scripts/export_zarr.py episodes/pnp_apple_banana --preset tactile --output datasets/pnp_tactile.zarr
python scripts/visualize_episode.py datasets/pnp_tactile.zarr --episode-index 0
```

Raw 保留每次手部反馈，适合排查短暂接触。Zarr 按控制拍对齐，保留逐指来源时间。配对导出时，触点坐标按每指分布力的采样时刻计算。

| 字段 | 含义 |
| --- | --- |
| `finger_tactile_force` | 每指三轴合力（N） |
| `taxel_tactile_force` | 每指 120 个触点的局部三轴读数（去偏后的 SDK 计数）。各点坐标轴不同，不能直接相加求合力。 |
| `taxel_xyz` | 触点在 xArm 基座系中的坐标（m），与分布力逐点对应 |

坐标和分布力的形状均为 `[T, 5, 120, 3]`，手指按拇指到小指排列。查看器中红色表示未接触，蓝色表示接触。`--contact-threshold` 只调整显示阈值，默认 5 个 SDK 计数。Raw 热力图中的灰色表示该指本次未更新。

## 真机数据训练

在 `dexmani_policy` 仓库根目录运行。任务名须与录制时一致。以下路径假定两个仓库位于同一目录下。

```bash
python -m dexmani_policy.train --config-name dp platform=dexmani_real task_name=pnp_apple_banana \
  zarr_path=../dexmani_real/datasets/pnp_rgb.zarr
python -m dexmani_policy.train --config-name dp3 platform=dexmani_real task_name=pnp_apple_banana \
  zarr_path=../dexmani_real/datasets/pnp_cloud.zarr
```

当前策略不使用触觉或电流，可直接读取含这些额外字段的 Zarr。`dataset.val_episodes` 只预留数据，不计算验证指标。

GAP、VO-DP 和 R3DP 可复用原分辨率 RGB 数据，训练前按 Policy 仓库的 `data/README.md` 提取视觉特征。

## 部署与接管

回到 `dexmani_real` 仓库，确保当前环境能导入 `dexmani_policy`。将 `POLICY` 设为可信的训练目录或模型文件。使用物体点云时还需加 `--task-dir 任务目录`。

检查点的 `action_key` 决定解码方式。`action` 给出 19 维关节目标，`action_ee` 给出 21 维末端位姿与手指关节目标，臂关节目标由 IK 求解。部署后可在 `run_config.yaml` 的 `effective_parameters.policy.action_key` 核对。

```bash
python scripts/run_policy.py "$POLICY" --check
python scripts/run_policy_with_dagger.py "$POLICY" --check
```

`--check` 核对输入和预处理，用合成观测试跑推理。对 `action_ee`，逐步解码整个预测窗口的 6D 旋转。RTC 同时检查普通和条件预测。预检不连接设备，不求解每步 IK，也不评估任务成功率或真机控制时延。

默认同步执行。异步执行需在同一配置中指定 `execution.mode: async` 和 `execution.prefetch_steps`。RTC 还需指定 `execution.rtc_guidance_cap`。配置只覆盖一次，可显式使用 [RTC 预设](../dexmani_real/configs/presets/rtc.yaml)。

```bash
python scripts/run_policy.py "$POLICY" --config dexmani_real/configs/presets/rtc.yaml --check
```

确认工位就绪后，选一条命令去掉 `--check` 运行，按 **B** 开始。

- **自主执行**默认不录制。需要保存数据时加 `--record rgbd`。
- **DAgger** 默认录制 RGB-D。按 **V** 接管，人工跟随时再按 **V** 交还策略。若用于训练，每轮只做一次连续纠正。

接管和交还时先进入保持，清除旧预测和 IK 参考。接管时保持手腕、手指稳定，等臂手实测停稳至少 0.30 秒。系统复核停稳后，用同一份臂手反馈建立腕部和抓握参考。首拍完整提交后才切换控制权。交还后用新观测重新推理。策略和回放跳过人手平滑，`action` 与关节回放也跳过 IK。

执行结果保存在 `rollouts/session_*/session_result.json`。保存 Raw 的轮次由会话结果指向 `episode.json`。未保存 Raw 时可直接在会话结果中查看提交故障。

## Python 入口

`run_session` 与命令行使用同一个会话。下面的函数只用来离线检查接口，返回最近一拍的臂手关节角。预检会实际调用传入的函数，请使用可信、无设备操作的代码。

```python
from dexmani_real import load_config, run_session

def predict(history):
    return history["joint_state"][-1]

if __name__ == "__main__":
    run_session(load_config(), policy=predict, task_name="pnp_apple_banana", control_hz=16, check=True)
```

- 函数策略使用同步模式，须提供任务名和控制频率。按需用 `observations` 选择 `joint_state`、`rgb`、`point_cloud`、`hand_pointcloud`、`object_pointcloud`、`camera_intrinsic` 和 `camera_extrinsic`。场景和物体点云不能同时选择。物体点云还需 `task_dir`。
- 每个输入是按时间从早到晚排列的 NumPy 数组，形状为 `[n_obs_steps, ...]`，不足时重复首帧。返回有限实数绝对目标 `[future_steps, D]`，单步可返回 `[D]`。默认 `action` 的 D 为 19。`action_key="action_ee"` 的 D 为 21，6D 旋转依次取旋转矩阵的前两列。
- 有递推状态时传入无参函数 `reset`。离线预热结束、每轮正式推理开始前，以及跳拍或接管导致历史中断后的首次推理前，会重置状态。
- `policy` 也可以传检查点路径，此时任务名、控制频率和输入输出布局取自模型。设置 `dagger=True` 启用接管。不传 `policy` 时使用 VR 示教，录制需提供 `task_name`。
- 主线程默认把 SIGTERM 转为退出请求，完成停机、封存和资源释放后恢复原处理器。宿主已有信号处理器或在工作线程调用时，须提供非阻塞的 `termination_requested=stop_event.is_set`，由宿主在退出时设置事件。预检不安装处理器。协作式退出依赖控制线程轮询，不能替代急停。

**只有 `check=True` 才是离线策略预检。** 默认会启动交互式真机会话，录制默认值和按键与对应脚本相同。成功返回 0。
