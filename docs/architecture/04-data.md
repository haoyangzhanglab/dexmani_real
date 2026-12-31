# 04　从 Raw 到训练样本与回放

[全景图](README.md) · [感知与对齐](03-perception.md) · 下一篇 [策略部署与人工接管](05-policy.md)

[Raw](#一轮记录如何落盘) · [动作验收](#怎样认定一条有效动作) · [回放与导出](#回放与导出的分流) · [拒收案例](#同一轮为什么有三个回放段和一个训练段) · [Zarr](#如何生成-zarr) · [只读核对](#用自己的文件核对一行) · [训练](#训练端如何接收)

Raw 按设备发布频率保留原始证据。Zarr 按选中的控制拍组织观测与目标。训练窗口再从每轮的有效范围内截取。**设备序号、Raw 控制行、Zarr 全局行和模型窗口索引是四套不同的编号。**

## 一轮记录如何落盘

[EpisodeRecorder](../../dexmani_real/datasets/raw/recorder.py) 为每轮分配独立的 `episode_id`。示教默认存入 `episodes/pnp_apple_banana/episode_<本地时间>/`。部署按会话保存于 `rollouts/session_<UTC 时间>/`，录制的轮次用 `episode_001` 等目录名。目录可以移动，身份由记录内的 ID 确认。

```text
episode_…/
├── episode.json          结束原因、故障阶段、提交失败和过流次数
├── data.h5
│   ├── meta              属性含来源、频率、关节名、标定和生效配置
│   ├── streams/
│   │   ├── arm, hand, overcurrent
│   │   ├── vr            有 VR 流时
│   │   ├── camera, depth 保存 RGB-D 时的帧表与原生深度
│   │   └── cloud         随 RGB-D 录制的在线物体跟踪结果
│   └── control/
│       ├── ticks         控制拍、冻结序号、控制反馈序号和跳过理由
│       ├── commands      位置请求、保持、提交目标和回执
│       └── events        按键引起的切换、保持、激活等事件
├── rgb.mp4               保存 RGB-D 时的彩色视频
└── hoi.h5                离线标注的可选附加文件
```

- **起点**　各流从当前序号向前保留必要的历史，为首拍插值提供左端点。过流事件从录制器启动后的第一条新告警读起。手部清零偏置写入 `effective_parameters.tactile_calibration`，Raw 触觉仍是原始计数。
- **写入**　写线程独占 HDF5 和编码器，按序号分批清空积压。深度逐行写 `uint16`，同一彩色帧连续复用时视频只编码一次。`libx264rgb` 使用 `crf=0`，视频时间基为微秒，HDF5 保留纳秒。[解码器](../../dexmani_real/datasets/raw/rgbd.py) 用帧号和 PTS 重建对应关系。不能把第 $i$ 个帧组直接当作第 $i$ 张视频图像。
- **封存**　控制线程在提交前登记命令，按 `command_id` 收集本轮臂回执。停机后 `seal` 固定各流末尾，补收回执。保存时写线程补齐到末尾并写控制表。写入完成、存在控制拍且决定保留后，写入摘要并从临时目录发布。
- **追错**　已分配暂存目录却未发布时，若有提交故障会尝试在目标目录旁写 `episode_*.submission-failures.json`，读取其中的 `events[]`。部署的 `session_result.json` 指向已发布的摘要，或直接记录未保存轮次的结果。`run_config.yaml` 保存会话设置、实际采集、训练和现场处理参数。

**发布状态与训练资格分开判断。** [部署报告](../../dexmani_real/experiments/session.py)中 `episodes[i].raw` 为 `null` 表示没有创建录制器。已收尾的录制看 `raw.status`。`published` 表示目录已发布，`episode` 指向摘要，异常结束的轮次也可能发布。`not_published` 表示无写盘错误但没有发布，例如丢弃或零拍。`failed` 表示收尾报错且未发布，优先查 `errors`、`raw.staging_path` 和 `raw.submission_failure_path`。

**过流次数为何与事件数不同？** [Trial](../../dexmani_real/experiments/rollout/episode.py) 在构造时记下告警序号，在停机、封存后计算差值 `overcurrent_count`。`streams/overcurrent` 从录制器启动才开始取样，止于封存。准备期早到的告警可能只计入摘要。另一个边界是 `warn_since_ns`，它在正式开始控制时才设置，决定过流是仅告警还是锁存停机。三者分别用于计数、取证和控制。

[Raw 结构](../../dexmani_real/datasets/raw/schema.py)定义流与命令类型，字段解释见[协议手册](06-protocols.md#从控制拍查到设备)。

## 怎样认定一条有效动作

[RawEpisodeReader](../../dexmani_real/datasets/raw/reader.py) 检查元数据与记录的一致性。正常结束原因为 `operator`、`quit` 或 `duration_complete`。提交失败、异常结束或非空错误阶段会使整轮失去回放和训练资格。

[命令索引](../../dexmani_real/datasets/raw/command_log.py) 用 `commands.tick` 关联 `ticks`，每拍至多一个 `kind=new`。保持单独保留。同一拍可以另有保持记录，所以不能逐行拼接两个表。

| 证据 | 核对内容 | 不满足时的典型原因 |
| --- | --- | --- |
| 拍与命令 | 冻结后才尝试提交，联合提交截止时间不越过本拍，`stage=complete` | `control_window`、`incomplete` 或实际失败阶段 |
| 臂目标 | 及时发布、取走、首次伺服在过期前开始并成功返回，后继位置发布遵守回执顺序 | `arm_unconfirmed`、`arm_receipt_order` |
| 手目标 | 正请求号、SDK 开始与回包、本进程确认顺序有效，允许正常码和规定过流告警码 | `hand_unconfirmed`、`hand_receipt_order` |
| 控制反馈 | 臂求解及提交复核两帧在发布时均有效，手的首次反馈在手部确认时仍有效 | `arm_feedback_stale`、`hand_feedback_unavailable` 等 |

这些检查确认命令的提交证据。观察真实跟踪误差时，应按采样时间另读 `streams/arm` 和 `streams/hand`，不能仅看 `servo_ok`。

## 回放与导出的分流

```mermaid
flowchart TB
    R["RawEpisodeReader"] --> Q["核对结束状态与断点<br/>验收命令和反馈"]
    Q --> P["回放 · 划分连续区间"]
    Q --> T["训练 · 验收整轮时序<br/>核对来源与切换"]
    P --> C["检查起姿要求、限位<br/>工作区与步长"]
    C --> E["关节预检或末端 IK 试算"]
    T --> H["选择一个连续监督段"]
    H --> O["按预设重建观测并编码标签"]
    O --> Z["按轮写入 Zarr，发布报告"]
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef review fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class R,T,H,O,Z data
    class P,C,E control
    class Q review
```

**回放。** `slot` 不连续、计划时间差偏离一个周期，或实际控制时间差超过 1.5 个周期都形成时钟断点。控制代数、动作来源变化或两拍间有保持也会断段。[回放预检](../../dexmani_real/experiments/replay.py) 允许取其中一个合格区间，`--rows START STOP` 选择同段内的半开范围。预检按当前限位、工作区与录制周期检查目标和录制反馈。

- `action` 直接用 Raw 关节目标。`action_ee` 从同一批臂目标做 FK，再用 `control_arm_sequence` 的录制反馈、模拟发布时钟与末端策略 IK 逐拍试算。两种模式都保留原手指关节目标。
- 只有 `--execute` 进入实际执行。起姿按 19 个关节比较，默认最大误差 10°，末端模式还核对录制臂起姿，不能用限幅后的首个 IK 解掩盖差距。在线重算可能得到不同冗余姿态。
- 选段为 $[a,b)$ 时，Raw 行 $i$ 的排期为 $t_0+(i-a)P$。首行从回放起点算，求解和提交都消耗该拍预算。超时或提交未确认就中止，不跳行补发。末行默认驻留 0.5 s，仍核对首次伺服回执。仅通过预检不能推断真实起姿或现场路径安全。

**训练。** [training_rows](../../dexmani_real/datasets/training/quality.py) 先检查整轮的控制与提交证据，再选监督行。随后才对入选行验证人工来源所需的 VR、按预设重建动态观测。时钟漏拍、异常保持、缺少动作或切换未标记都可能拒收整轮。纯 VR 示教即使只在两拍间出现 `clutch` 事件也会拒收。

| 哪些拍没有新目标也可通过控制检查 | 允许条件 |
| --- | --- |
| 首条位置动作之前 | 纯示教可为 `vr_start`、`vr_pending`。策略与 DAgger 可为 `prediction_pending` |
| DAgger 交接中 | `phase=HOLD` 且原因为 `arm_hold_pending`、`expert_paused`、`vr_wait`、`return_pending`、`prediction_pending`、`discard_pending`、`control_changed` 或 `hoi_before_segment` |
| 正常停止的末拍 | `stopped_before_submit`。已有提交或其他跳拍证据时，录制器不会用这个原因覆盖 |

这些例外只解释空拍。所有保持命令还须 `stage=complete`，臂保持另查发布时间窗，手保持另查写入确认。`insufficient_budget` 不在空拍例外中。运行时可以跳过一拍继续控制，导出时仍可能拒收整轮。

| `--supervision` | 采集来源 | 选择结果 |
| --- | --- | --- |
| `human`，默认 | `teleop` | 一个连续的 `teleop` 动作段，验证 VR |
| `human` | `dagger_intervention` | 只取 `EXPERT` 的 `expert` 行。无专家段通常跳过，多段不连续则拒收 |
| `policy` | `policy_rollout` | 一个连续的 `policy` 动作段。DAgger 自主部分不属此来源 |

## 同一轮为什么有三个回放段和一个训练段

下面的离线算例使用两轮合成 Raw，包含控制表、反馈、VR、原生深度与按时间戳编码的彩色视频。第一轮有 80 拍连续示教，第二轮有 78 拍，内含一次[人工接管与交还](05-policy.md#接管时控制表怎样变化)。两轮均为 16 Hz，使用 64×48 测试图像和模拟标定。示例只检查文件、时钟、验收与几何计算，未模拟实际抓握和接触。

| 第二轮 Raw 行 | 当前阶段 | 回放候选段 | `human` 监督 |
| --- | --- | --- | --- |
| `[0,35)` | `POLICY` | 第 0 段，35 步 | 排除策略动作 |
| `[35,41)` | `HOLD`，等待人工 | 无 | 核对等待原因 |
| `[41,65)` | `EXPERT` | 第 1 段，24 步 | 全部选入 |
| `[65,71)` | `HOLD`，等待策略 | 无 | 核对等待原因 |
| `[71,78)` | `POLICY` | 第 2 段，7 步 | 排除策略动作 |

第 1 段的关节与末端回放预检都通过，首末行计划时间差为 $(24-1)/16=1.4375$ s，未计末行驻留。选择 `--rows 34 42` 会跨过保持段，预检拒绝。训练导出先验收全部 78 拍，再取 24 条专家动作。下表列出在独立副本上改变记录后得到的结果。

| 改变的证据 | 回放候选段的变化 | `human` 导出结果 |
| --- | --- | --- |
| 第 48 行缺少臂成功回执，`servo_ok=false` | 专家段变成 `[41,48)` 和 `[50,65)` | 第 48 行 `arm_unconfirmed`，后一行还受前序回执约束 |
| 仅令第 48 行的手确认时间等于提交截止时间 | 专家段变成 `[41,48)` 和 `[49,65)` | 第 48 行 `hand_unconfirmed` |
| 专家段沿用此前保持段的 `generation` | 三个区间不变 | 第 41 行 `unmarked_handoff` |
| 第 74 行起 `slot` 多跳一格 | 最后一个策略段在第 74 行切开 | 第 74 行 `control_gap`，前面的专家段也被拒收 |
| 末段改为专家控制，命令来源同步修改 | 区间不变，末段来源改变 | 第 71 行 `multiple_training_segments` |
| 中间段改为策略控制，命令来源同步修改 | 区间不变，均由策略控制 | 普通批量导出跳过，原因 `no_expert_intervention` |

第一行尤其容易漏查。[臂回执顺序检查](../../dexmani_real/datasets/raw/command_log.py)要求下一次位置发布前，上一条臂目标已有成功回包。第 49 行自身的首次伺服成功也无法补足第 48 行的证据。这里修改的是离线副本，不能据此推断真机会在上一目标未确认时继续发位置目标。

## 如何生成 Zarr

[导出器](../../dexmani_real/datasets/training/export.py) 合并命令行目录与 `export.sessions`，按 `include` 选择来源名、按 `holdout` 排除留出 ID。已接纳的 `episode_id` 不能重复登记。显式指定的来源必须通过，包括原本会跳过的无专家轮次。

| [预设](../../dexmani_real/configs/real.py) | 除 `joint_state` 外的观测 | 动作列 | 特有依赖 |
| --- | --- | --- | --- |
| `rgb` | `rgb` | `action`、`action_ee` | 彩色帧时钟 |
| `cloud`，默认 | `point_cloud` | `action`、`action_ee` | 原生 RGB-D、录制外参，默认还需当时的桌面 |
| `hoi` | `hand_pointcloud`、`object_pointcloud` | `action` | 手部模板及完整物体跟踪。优先使用 Raw 的 `cloud` 流，缺少该流才读 `hoi.h5` |
| `tactile` | `finger_tactile_force`、`taxel_xyz`、`taxel_tactile_force` | `action` | 本轮清零信息和逐指时间 |

自定义 `export.presets` 可组合现有字段，名称不能覆盖内置预设。单独导出的分析字段不一定能被当前策略接收。感知分支见[选样与特征计算](03-perception.md)。

[encode_actions](../../dexmani_real/actions.py) 从合格的关节目标 $q^\star=(q_a^\star,q_h^\star)$ 编码两种绝对动作。令 $(p,R)=\mathrm{FK}(q_a^\star)$，旋转矩阵列从 0 编号。

| 字段 | 单拍 `float32` 列顺序 | 来源 |
| --- | --- | --- |
| `joint_state` | 臂 7 + 手 12，rad | 动作前对齐的实测关节 |
| `action` | 臂 7 + 手 12，rad | `arm_target` 和 `hand_target` |
| `action_ee` | $p$ 三维 m，$R$ 前两列各三维，手 12 维 rad，共 21 维 | 已验收臂目标的 FK 和同一手目标 |

因此 IK 前的腕部请求和模型原始预测均不能直接替代标签。训练也无需为异步推理整体平移动作。

[TrainingZarrWriter](../../dexmani_real/datasets/training/zarr_store.py) 分批写状态与图像，检查任务、周期、相关分辨率、深度尺度、桌面与 HOI 处理定义的一致性。只有完整写完一轮才登记来源。坏 Raw 可回滚本轮并继续，系统或写盘错误会向上抛出。

- 正常发布时，`export_report.json` 给出接纳、跳过、排除和拒收结果。非显式批量选择允许部分轮次被拒。
- 显式选择有拒收，或没有可接纳轮次时，不发布 Zarr，报告放在目标旁的 `<名称>.failed-<ID>.json`。先查 `reason`、`device`、`tick` 和 `timestamp_ns`。入口参数或文件系统错误可能早于报告生成。

## 从训练行追溯到命令

根属性 `format=dexmani.real.canonical`，`dt` 是控制周期秒数。`task_name`、`supervision`、`holdout_ids`、`episodes`、`data_processing` 分别说明任务、监督类型、留出身份、各轮来源和处理定义。训练列在 `data/`。动态观测对应的 `meta/` 时间与序号列随模态出现，`meta/episode_ends` 给出每轮累计的排他结束位置。

上述两轮经 `rgb` 和 `cloud` 分别导出，`episode_ends=[80,104]`，第二轮 `raw_range=[41,65]`。查询全局行 87，先找到第二轮，再计算 $41+(87-80)=48$。这是 Raw 控制表的零基行号。若查询行恰好是 80，应进入第二轮首行 41，所以查找使用 `side="right"`。

```mermaid
flowchart LR
    Z["Zarr 行 87"] -->|轮内偏移 7| T["Raw 行 48<br/>EXPERT"]
    T -->|冻结| S["相机 135<br/>臂 188 · 手 306"]
    T -->|kind = new| C["命令 44<br/>手请求 44"]
    S --> O["对齐实测<br/>0.14 或 0.13 rad"]
    C --> A["已验收目标<br/>0.14 rad"]
    classDef data fill:#e7f4f0,stroke:#23776d,color:#154e48
    classDef control fill:#eaf1fc,stroke:#4469a0,color:#183759
    classDef evidence fill:#fff1dc,stroke:#ab6a1e,color:#6d3e05
    class Z,T control
    class S,O data
    class C,A evidence
```

图中只列臂第一关节。命令号和手请求号碰巧相同，两者独立分配。两种导出共 104 行，`action` 和 `action_ee` 各自在两份 Zarr 中逐值相同，`joint_state` 的差异见[第 48 拍的选样过程](03-perception.md#同一控制拍的四种对齐)。若两份导出接纳的轮次或顺序不同，应按 `episode_id` 和 Raw 行号重新匹配。

### 用自己的文件核对一行

在仓库根目录设置环境变量 `STORE` 为本版本导出的 RGB 或场景点云 Zarr 目录（保留 `export_report.json`），`EPISODE` 为对应的 Raw 目录，`ROW` 为 Zarr 全局行号。下面的 Python 代码只读文件，先按导出时的 VR 时效复验整轮监督范围，再核对该行的截止时间和两种动作标签。计算末端标签需要 [geometry 依赖](../../pyproject.toml)。

```python
import json
import os
from pathlib import Path
import numpy as np
import zarr
from dexmani_real.actions import encode_actions
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.training.quality import training_rows
from dexmani_real.datasets.training.zarr_store import read_episode_index
from dexmani_real.kinematics.forward import XArm7Kinematics

store = Path(os.environ["STORE"])
root = zarr.open_group(str(store), mode="r")
report = json.loads((store / "export_report.json").read_text(encoding="utf-8"))
episodes, ends = read_episode_index(root)
row = int(os.environ["ROW"])
if not 0 <= row < ends[-1]:
    raise IndexError(row)
episode = int(np.searchsorted(ends, row, side="right"))
start = int(ends[episode - 1]) if episode else 0
source = episodes[episode]
tick = source["raw_range"][0] + row - start

with RawEpisodeReader(os.environ["EPISODE"], tactile=()) as raw:
    if (raw.episode_id != source["episode_id"]
            or raw.source_metadata["collection_source"] != source["collection_source"]
            or raw.episode_id in root.attrs["holdout_ids"]):
        raise ValueError("Raw 来源不匹配或已留出")
    rows = training_rows(
        raw, root.attrs["supervision"], vr_max_age_s=report["max_sample_age_s"]["vr"]
    )
    if rows is None or [int(rows[0]), int(rows[-1]) + 1] != source["raw_range"]:
        raise ValueError("监督范围与导出记录不一致")
    command = raw.actions[tick]
    np.testing.assert_equal(root["meta/cutoff_ns"][row], raw.ticks[tick]["cutoff_ns"])
    targets = raw.label_targets(np.array([tick]))
    labels = encode_actions(targets, ("action", "action_ee"), arm_fk=XArm7Kinematics())
    for key, expected in labels.items():
        np.testing.assert_allclose(
            root["data/" + key][row], expected[0], rtol=0, atol=1e-6, equal_nan=False
        )
    print(raw.episode_id, tick, command["command_id"], command["hand_request_id"])
```

`raw.actions[tick]` 已按 `kind=new` 建好索引，保持记录另看 `raw.boundaries.holds`。接着按[协议时序](06-protocols.md#从控制拍查到设备)核对命令。该片段不重算视觉或触觉。检查图像时用 `meta/image_sequence` 减去 Raw 相机流首序号得到帧表行。检查触觉时须启用对应的 Raw 触觉通道，再按 `meta/hand_sample_sequence` 和[逐指时钟](03-perception.md#触觉与触点配对)定位。

## 训练端如何接收

在 `dexmani_policy` 仓库中，`configs/platform/dexmani_real.yaml` 选择真机格式和 `action_key`。`datasets/real.py` 的 `read_index` 验证身份、来源范围、监督与留出，`selected_processing` 验证动作语义、对齐与所需特征定义。`datasets/sequence.py` 按轮切窗和填充。这里的路径均相对该仓库的 `dexmani_policy/` 包。

### 从全局行到训练窗口

设历史长度为 $T$，训练窗口长度为 $H$，则未来动作数 $F=H-T+1$。最后一帧观测和当前动作都在窗口下标 $T-1$。例如 $T=2,H=16$，观测为 $[t-1,t]$，训练动作从 $t-1$ 起，部署返回从 $t$ 起的 15 个预测。轮首缺少历史就重复本轮首帧，轮尾缺少动作则重复本轮末帧。实际执行步数由[策略调度](05-policy.md)确定。

`EpisodeStore.split` 先按来源划分训练与验证，再按最少真实帧数 $M$ 筛选。对进入训练集、长度为 $L$ 的一轮，`SequenceDataset` 生成 $L-M+1$ 个动作训练窗口。设 `n_action_steps` 为 $K=3$，两轮都用于训练，按原顺序读取，索引从 0 开始。

| `mask_action_padding` | $M$ | 80 行示教 | 24 行专家段 | Zarr 行 87 作为当前动作的窗口索引 |
| --- | --- | ---: | ---: | ---: |
| `False` | $F-K+1=13$ | 68 个窗口 | 12 个窗口 | $68+7=75$ |
| `True` | 1 | 80 个窗口 | 24 个窗口 | $80+7=87$ |

两种设置在该窗口都取第 86、87 行观测，第 87 行对应 Raw 第 48 行。差异出现在轮尾。关闭掩码时最后一个窗口的当前行是 91，动作末尾额外重复第 103 行两次。开启掩码时允许以 103 为当前行，`action_valid` 在填充前标记真实目标。此时从当前动作往后的 15 个位置中只有第一个有效。这里统计的是切窗前后可用的样本数，训练加载器还可打乱读取顺序。

可用[实验指南中的只读查看命令](../../scripts/README.md#查看与回放)检查 Raw 和候选段。训练命令及双动作对照见[真机数据训练](../../scripts/README.md#真机数据训练)。
