# 03　感知、标定与观测对齐

[全景图](README.md) · [运动控制](02-control.md) · 下一篇 [数据与回放](04-data.md)

[字段表](#观测字段速查) · [对齐算例](#同一控制拍的四种对齐) · [一致性核对](#如何复核在线和离线的一致性) · [标定](#坐标系与标定) · [场景点云](#rgb-d-到场景点云) · [模板](#手部与物体模板) · [触觉](#触觉与触点配对)

在 `pnp_apple_banana` 中，可以用校正后的 RGB、带颜色的场景点云，或分别表示手和物体的两组模板点云描述同一次抓取。选择观测字段会同时改变采集依赖、参与对齐的时钟和有效期。先看一拍怎样选样，再看各类特征怎样生成。

## 在线与离线的公共路径

```mermaid
flowchart TB
    L["在线 · 当前各流最新序号"] --> T["冻结上界与 cutoff_ns"]
    R["离线 · Raw 拍与原始流"] --> T
    A["检查点布局或导出字段"] --> S["ObservationSpec<br/>确定时钟和历史"]
    T --> B["align_observation<br/>选帧、插值、验时效"]
    S --> B
    B --> F["ObservationFeatures<br/>计算实测与几何特征"]
    F --> P["在线 · 按历史堆叠后预测"]
    F --> Z["离线 · 按批写 Zarr"]
    L --> C["另读控制反馈与提交前反馈"]
    C --> J["IK、限速和提交复核"]
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef device fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class A,R,L,P,Z data
    class S,T,B,F control
    class C,J device
```

[ObservationSpec](../../dexmani_real/observations/spec.py) 根据字段确定 `history_fields`、`joint_inputs`、相机时钟和触觉通道。检查点即使省略了一些训练列，也可能继承导出时用于确定参考时间的反馈依赖。在线由 [PolicyInputs](../../dexmani_real/policies/inputs.py) 从共享内存读，离线由 [Training 样本构建](../../dexmani_real/datasets/training/samples.py) 从 Raw 读。二者共用[对齐算法](../../dexmani_real/observations/alignment.py)和[特征计算](../../dexmani_real/observations/features.py)。

### 观测字段速查

下面覆盖 `OBSERVATION_FIELDS` 中的全部 14 项。形状为 Zarr 单行，除特别标明外均为 `float32`。`H,W` 为校正彩色图的高和宽，`N` 为对应配置点数，默认均为 1024。“部署”指[真机输入检查](../../dexmani_real/policies/deployment.py)允许出现该字段，具体组合还要匹配检查点。

| 字段 | 单行形状 | 计算依据 | 部署 |
| --- | --- | --- | --- |
| `joint_state` | `[19]` | 同一参考时刻的臂手实测角，rad | 可选 |
| `eef_pose` | `[9]` | 实测臂角 FK，基座系 XYZ 与旋转前两列 | 否 |
| `fingertip_xyz` | `[5,3]` | 臂手实测 FK，基座系 m | 否 |
| `hand_current_ma` | `[12]` | 参考时刻及之前的最近手部电流 | 否 |
| `hand_pointcloud` | `[N,3]` | 对齐关节与手部模板，基座系 m | 可选 |
| `object_pointcloud` | `[1024,3]` | 完整跟踪场景与物体模板，基座系 m | 视觉 |
| `point_cloud` | `[N,6]` | 原生深度与彩色，基座系 XYZRGB | 视觉 |
| `rgb` | `uint8[H,W,3]` | 校正后的 RGB，保留通道顺序 | 视觉 |
| `depth` | `uint16[H,W]` | 彩色相机光轴深度计数，乘 `depth_scale_m_per_unit` 得 m | 否 |
| `camera_intrinsic` | `[9]` | 彩色相机 3×3 内参矩阵逐行展开 | 否 |
| `camera_extrinsic` | `[12]` | 基座到彩色相机的 3×4 变换逐行展开 | 否 |
| `finger_tactile_force` | `[5,3]` | 去偏后的逐指三轴合力，N | 否 |
| `taxel_tactile_force` | `[5,120,3]` | 去偏后的逐点三轴计数，保留局部轴 | 否 |
| `taxel_xyz` | `[5,120,3]` | 末节连杆 FK，基座系 m。配对分布力时按指重算 | 否 |

`eef_pose` 与 `action_ee[:9]` 的布局相同，前者从动作前实测角计算，后者从通过回执验收的臂目标计算。两者相减会混入动作增量，不能单独作为跟踪误差。

### 五类时间与序号上界

| 名称 | 物理含义 |
| --- | --- |
| `timestamp_ns` 或 `recv_ts_ns` | 主机侧采样、读操作起点或接收时间，取决于设备。复用值保留其原时刻 |
| `available_ns` | 样本载荷写完、公布序号前的时间 |
| `cutoff_ns` | [capture_tick](../../dexmani_real/observations/snapshot.py) 读完各流最新序号后取得的截止时间 |
| `reference_ns` | 各参与源最新可用时刻的最小值，受配图和跟踪源帧约束 |
| `source_ns` | 这一组观测实际依赖的最早时间，可能来自关节插值左端或某一指的触觉 |

`arm_sequence`、`hand_sequence`、`camera_sequence` 等是各流在本拍冻结的**序号上界**。逐路读取并非原子操作。某流在读取其序号后、记录 `cutoff_ns` 前又发布了一帧，即使时间合格，新帧也不能补进来。时差按主机单调纳秒计算，UTC 字段只作实验登记。

### 选样规则

1. 取截止序号以内的历史，检查发布时刻。参考时刻先受所需臂手反馈限制，再由相机候选或指定跟踪源帧收紧。
2. 单独 RGB 用 `rgb_timestamp_ns`，单独深度用 `depth_timestamp_ns`。成对图像和点云用两者较早值。普通 RGB-D 先排除两路偏差过大或任一通道超前超过一个相机周期的组合。普通图像选最近帧，等距取较新帧，同一时间取最后发布的一组。HOI 固定到跟踪源帧，并验证 `camera_floor`。选中帧的配图时间与参考时间之差不能超过一个相机周期。
3. 关节时间恰好命中时取该时刻最后一条记录。否则以 $t_0<t_r<t_1$ 的可见样本线性插值。两端有重复时间也各取最后一条，间隔不能超过对应反馈的两个周期。右端可晚于参考时刻，禁止外推。

   $$
   q(t_r)=q(t_0)+\frac{t_r-t_0}{t_1-t_0}\bigl(q(t_1)-q(t_0)\bigr)
   $$

4. 电流和触觉取不晚于参考时刻的最后一条手部反馈，并保留逐指来源时间。配对触点坐标还需在每指分布力的时间重新插值。
5. 每个来源 $i$ 以实际依赖时间 $t_i$ 和该模态时效上限 $a_i$ 计算过期时刻。整组 $t_{\rm expire}=\min_i(t_i+a_i)$。最早的样本未必最先失效。截止时刻达到该值就拒绝，在线耗时计算后还会重查。

默认臂、手、图像、HOI、触觉时效分别为 160、200、约 133、250、100 ms。单独导出物体点云受 HOI 时限约束，同时依赖图像时取更严的上限。部署时即使模型删掉了图像列，也要遵守训练时继承的 `image_max_age_s`。导出仅含动作和固定标定时无需动态选样。

## 同一控制拍的四种对齐

取[两轮合成 Raw](04-data.md#同一轮为什么有三个回放段和一个训练段)中第二轮的第 48 行。为便于读表，以下把主机单调时钟减去 3.9 s 后换算为 ms，保留三位小数。`cutoff_ns` 为 4 000 000 000 ns，即表中 100 ms。表内只展示臂第一关节。

| 流 | 上一条 | 最新一条 |
| --- | --- | --- |
| 臂 | 序号 187，50 ms，0.10 rad | 序号 188，90 ms，0.14 rad，92 ms 发布 |
| 手 | 序号 305，60.667 ms | 序号 306，94 ms，96 ms 发布 |
| 相机 | 帧组 134，RGB 57.667 ms，深度 46.667 ms | 帧组 135，RGB 91 ms，深度 80 ms，93 ms 发布 |

以下以四种内置预设对照同一拍。`rgb` 与 `cloud` 用原合成记录。`hoi` 与 `tactile` 只在第二轮的独立副本中补入合成位姿标注、触觉和零偏置，保持控制表及臂手关节流相同。后两份 Zarr 仅有 24 条专家动作，因此 Raw 行 48 在其中是全局行 7。四份导出的这 24 个 `action` 逐值一致。

| 导出预设 | `image_sequence` | `reference_ns` 换算 | `source_ns` 换算 | `joint_state[0]` |
| --- | ---: | ---: | ---: | ---: |
| `rgb` | 135 | 90 ms | 60.667 ms | 0.14 rad |
| `cloud` | 135 | 80 ms | 50 ms | 0.13 rad |
| `hoi` | 134 | 46.667 ms | 10 ms | 0.10 rad |
| `tactile` | 无此列 | 90 ms | 10 ms | 0.14 rad |

RGB 的参考上限为 $\min(90,94,91)=90$ ms，臂直接取样，手插值用到 60.667 ms。彩色图比参考时刻晚 1 ms，但在本拍冻结前已经可见。点云上限为 $\min(90,94,80)=80$ ms，臂插值得 $0.10+(0.14-0.10)\times30/40=0.13$ rad。两次都选帧组 135。

HOI 副本中，帧组 135 的苹果标注无效，上一组 134 的三个物体都有效。离线标注选到 134，整组观测随之回到 46.667 ms。用于臂插值的序号 186、187 分别在 10、50 ms，第一关节均为 0.10 rad。若 `camera_floor` 改为 135，回退到 134 会触发 `hoi_before_segment`。这里验证了完整场景选择与对齐，没有运行物体检测和姿态跟踪模型。

触觉副本中，关节仍以 90 ms 为参考，触点要用各指自己的时间。拇指复用上一条分布力，令关节插值也用到了 10 ms 的样本。详见[逐指时钟](#触觉与触点配对)。

下一条臂反馈 189 在 132 ms 才发布。它能参与[命令 44 的提交复核](06-protocols.md#从控制拍查到设备)，不能用于重算本拍观测。这也解释了为什么对照训练要分别匹配 `episode_id + raw_range`、选样时钟和动作目标。

**为什么 Raw 的第 48 行里这三列却都是 0？** `capture_tick` 先把 `reference_ns`、`source_ns`、`image_sequence` 置零。策略分支的 `get_observation` 在对齐成功后才写这三列。人工分支直接读 VR 与控制反馈，因此这条专家行只有冻结序号等原始依据。表中的三个结果来自[导出时按所选字段重新对齐](../../dexmani_real/datasets/training/samples.py)，要查对应 Zarr 的 `meta/`。即使某拍在线写过对齐值，也不能据此认定那一拍实际发起过推理。

### 如何复核在线和离线的一致性

跨模态允许选样结果不同。若要验证同一模态的在线和离线路径，先固定 Raw 行、训练处理定义与标定，再逐层对照。下面是这两轮合成数据的核对方法。

1. 读取第二轮 `[41,65)` 的冻结序号和时间，将录制样本作为在线读流接口的输入，按原帧号解码图像。给 [get_observation](../../dexmani_real/policies/inputs.py) 提供模拟控制反馈和时钟。保留源时间与发布时间，逐拍比较 `image_sequence`、`reference_ns`、`source_ns`。
2. 每次只保留本段最近两帧，调用 `stack_history`。离线取 `[80,104)` 的 Zarr 行配对。首拍使用 `[80,80]`，下一拍使用 `[80,81]`，最后为 `[102,103]`。这里从专家段独立构造测试窗口，实际专家控制不运行策略预测。
3. 分别比较每个输入张量。RGB 分支的 `[2,48,64,3]`、场景点云分支的 `[2,1024,6]` 及两者的 `[2,19]` 关节历史，在各自的 24 个窗口内都与离线结果逐值相同。

该验证覆盖模拟输入下的选帧、插值、几何和历史堆叠。实际设备延迟、共享内存并发、模型输出和真机运动另行验证。若时钟已不同，先查冻结窗口和 `camera_clock`。时钟相同而数值不同时，再查图像校正、标定、点云滤波和列顺序。

## 坐标系与标定

约定 `T_A_from_B` 将 B 系点变换到 A 系。位置用 m，角度计算用 rad，配置项带 `_deg` 时才用度。下面的箭头表示点坐标的变换方向。

```mermaid
flowchart LR
    D["深度相机"] -->|彩深外参| C["彩色相机"]
    O["物体局部系"] -->|跟踪位姿| C
    C -->|手眼标定| B["xArm 基座"]
    X["触点或手部局部点"] -->|手指 FK| H["掌根"]
    H -->|固定安装| E["custom_eef_link"]
    E -->|机械臂 FK| B
    classDef camera fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef arm fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef base fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class D,C,O camera
    class X,H,E arm
    class B base
```

- **VR 朝向。** 操作者面朝基座 +X。[朝向估计](../../dexmani_real/calibration/vr_heading.py) 将头部前向投至水平面，按最短角差剔除离群值，再估计平均方向。`vr_transform.json` 保存方向角 $\theta$，加载时绕 Z 旋转 $-\theta$。平移原点由每次腕部建锚确定。
- **固定相机。** [手眼标定](../../dexmani_real/calibration/hand_eye.py) 用移动末端的 ArUco 和已知末端位姿，检查转轴激励，比较 TSAI、PARK、HORAUD、ANDREFF、DANIILIDIS。对每个候选，$T_{E\leftarrow B}T_{B\leftarrow C}T_{C\leftarrow M}$ 应在各姿态保持恒定。按是否通过位置与旋转 RMS 阈值、位置 RMS、旋转 RMS 依次排序。`cameras.json` 按相机序列号选择。
- **桌面。** [RANSAC 拟合](../../dexmani_real/calibration/table_plane.py) 在基座系拟合 $z=ax+by+c$，将 $(-a,-b,1,-c)$ 按法向长度归一化。复核倾角、正交残差、内点数及比例、XY 短主轴覆盖，保存 `table_plane.json`。重复拍摄一条窄带不能补足平面覆盖。

[标定读取](../../dexmani_real/calibration/io.py) 区分部署相机、离线导出和手动 HOME。Raw 快照保留彩色相机到基座的变换，导出使用本轮的标定。可选特征 `camera_extrinsic` 则展开其逆变换 $[R^\top\mid -R^\top t]$，方向为基座到彩色相机。手动 HOME 每次重新核对现有桌面与相机标定。

## RGB-D 到场景点云

[RealSense](../../dexmani_real/cameras/realsense.py) 默认请求 640×480、30 fps。录制取顺序帧，预览可取最新帧。分别追踪彩色和深度帧号，复用某通道时保留该通道第一次接收时间。图像校正和深度投影共用彩色相机像素网格。

1. [DepthProjector](../../dexmani_real/geometry/projection.py) 由原生深度计数和尺度得到光轴深度 $Z_d$。按内参与畸变模型获得射线 $r_d=(x,y,1)^\top$，令 $X_d=Z_dr_d$。变换并投影到彩色网格。覆盖重叠处保留最近的正 $Z_c$，空洞为零。
2. [原生深度过滤](../../dexmani_real/geometry/depth.py) 默认保留 0.3 至 1.5 m，3×3 窗内至少有 2 个有效邻点，含中心的深度极差不超过 30 mm。
3. [场景处理器](../../dexmani_real/observations/point_cloud.py) 将基座平面变换到深度系，按有符号高度过滤。默认保留高于平面 10 mm 的点，`null` 关闭，0 仍过滤。再把 XYZ 变到基座系，按 `pointcloud.workspace` 裁剪，给可见点取色。此裁剪框独立于臂末端工作区。
4. [体素与邻域过滤](../../dexmani_real/geometry/cloud.py) 默认用 5 mm 体素求 XYZ 和 RGB 均值，以 12 mm 半径、至少 6 个邻居和最少 10 点连通分量去噪。点数多于目标时按 XYZ 作[固定起点最远点采样](../../dexmani_real/geometry/sampling.py)，同步取色。等于目标时保持顺序，非空但点数不足时循环复用索引，空云不能作为有效场景输入。

默认输出 `float32[1024,6]`，列为基座系 XYZ 和范围为 $[0,1]$ 的 RGB。可选 `depth` 是投到彩色网格的光轴深度计数。场景 XYZ 保留原生深度几何，不能直接拿该输出深度反投影来复现全部点。

## 手部与物体模板

手部点云由实测关节和局部网格模板产生，物体点云由模板和估计位姿产生。模板固定了表面点的身份与顺序，可以包含当前相机不可见的表面。

| 分支 | 产生过程 | 关键约束 |
| --- | --- | --- |
| [手部模板](../../dexmani_real/observations/hand_template.py) | 网格分段采样 → 腕部和各手部连杆 FK → 按 `offsets` 拼回基座系 | SDK 关节顺序与 URDF 显式映射，默认 1024 点 |
| [物体任务](../../dexmani_real/object_tracking/task.py) | [任务描述](../../assets/pointcloud_template/object/pnp_apple_banana/task.json) 中的 apple、banana、bowl → 米制网格与分段模板 → 每个物体的相机系位姿 → 基座系 | 整组共 1024 点，核对对象名、模板摘要、跟踪网格与配置 |

[cordvip_geometry](../../third_party/cordvip_geometry/README.md) 用 Grounding DINO 和 SAM 2 检测分割，Cutie 跟踪掩码，FoundationPose++ 估计刚体位姿。[在线进程](../../dexmani_real/object_tracking/online.py) 从请求后的最新同步帧开始。缺少任一物体时不发布部分结果，保留上次完整结果的原时间。读取端核对请求序号、源帧、控制段下界和时效。

[离线标注](../../dexmani_real/datasets/raw/hoi_annotations.py) 按相机帧保存位姿与有效性。[Raw 读取器](../../dexmani_real/datasets/raw/reader.py) 在当拍冻结序号前选最近的完整场景，核对标定与帧时序。场景点云与物体点云需要不同配图时钟，不能在一份导出预设中同时选择。

## 触觉与触点配对

[XHand 反馈](../../dexmani_real/robots/xhand/feedback.py) 按指尖板状态分别更新合力和分布力。不能更新的手指保留旧值及原时间，时间 0 表示尚无样本。Raw 以 `int16` 存储计数，XY 的 SDK 范围为 −128 至 127，Z 为 0 至 255。

[每轮清零](../../dexmani_real/robots/xhand/tactile_calibration.py) 先检查五指无接触，清除旧时间并复位传感器。默认取 5 个完整样本估计逐轴偏置，再取独立验证帧。全部样本相对偏置的三轴残差峰值须在阈值内。验证帧时间成为 `valid_from_ns`。不完整样本可暴露接触，不能用于估计偏置。

| 特征 | 单拍形状 | 计算与单位 |
| --- | --- | --- |
| `hand_current_ma` | `[12]` | 手部反馈的最近历史值，mA |
| `finger_tactile_force` | `[5,3]` | 合力减偏置再乘 0.1，指系 N |
| `taxel_tactile_force` | `[5,120,3]` | 分布力减偏置，每个触点的局部 SDK 计数 |
| `taxel_xyz` | `[5,120,3]` | 拇指 T30，其余 T16，按 SDK 点序从末节连杆变到基座系，m |

`taxel_xyz` 单独导出用参考时刻。与分布力一起导出时，[paired_taxel_xyz](../../dexmani_real/observations/features.py) 用各指实际采样时刻的臂手关节角计算位置。同一行五指可来自不同时间。坐标变到基座系后，力仍保留各触点局部轴，不能直接相加当作合力。当前[部署接口](05-policy.md#检查点是部署入口)不消费触觉与电流。

**逐指时间算例。** 上面第 48 行的参考时刻是 90 ms，手反馈 306 在 94 ms，取不晚于参考时刻的 305。该记录中拇指分布力来自 27.333 ms，其余四指来自 60.667 ms。拇指 FK 用到臂反馈 186、187，整拍 `source_ns` 对应 10 ms。最早过期的却是拇指分布力，截止时刻达到约 $27.333+100=127.333$ ms 即报 `hand_tactile_dense_stale`。即便仍在时限内，任一指的来源早于 `valid_from_ns` 也会被拒绝。

[RawEpisodeReader](../../dexmani_real/datasets/raw/reader.py) 默认 `tactile=()` 跳过触觉载荷和偏置加载。读全部已录通道用 `tactile=None`，只读分布力用 `tactile=("dense",)`。排查 `hand_tactile_uncalibrated` 时先确认调用方请求了所需通道，再核对本轮清零信息。

查看导出结果时，[read_tactile_clock](../../dexmani_real/datasets/training/zarr_store.py) 检查 `meta/hand_sample_sequence`、`meta/tactile_aggregate_timestamp_ns` 或 `meta/tactile_dense_timestamp_ns`。按实际导出的通道核对每指的时间关系 $t_{\rm source}\le t_{\rm finger}\le t_{\rm reference}\le t_{\rm cutoff}$。这一步可以发现时间列异常，无法替代对原始计数、清零和 FK 的复核。
