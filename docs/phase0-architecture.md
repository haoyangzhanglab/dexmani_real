# DexMani Real · Phase 0 行为基线

本报告记录基准 `1294effef1fc31b4854758bc5b6b554cb3c26019` 的审查结果和 Phase 0 的无硬件测试。下文六项预测期限失败已在 Phase 1A 修复。当前的邮箱、伺服和 XHand 提交规则见[机器人控制契约](../README.md#机器人控制契约)。

## 阶段记录导航

本页保留 2026 年 11 月的阶段验收。表中提交标识对应各阶段的归档版本，测试结果适用于各节记载的工作树与运行环境。日常安装、启动及测试命令见[项目 README](../README.md)。

| 章节 | 归档版本 |
| --- | --- |
| [Phase 0 基线与审查](#a-实际调用链及所有权) | 基线 `1294eff`，审查与测试归档 `9ae13a2` |
| [Phase 1A/B 无硬件复核](#后续阶段的无硬件复核) | `9ffc75d`、`3e0e1a2` |
| [Phase 1D 控制契约与验收](#phase-1d-控制契约与验收) | `60557a2`、`3505743` |
| [Phase 2 试次生命周期](#phase-2-试次生命周期) | `e8bec52` |
| [Phase 3 动作调度](#phase-3-动作调度) | `375d53d` |
| [Phase 4 特征计算与文件边界](#phase-4-特征计算与文件边界) | `3838eb3`、`926a075` |
| [Phase 5 可选感知边界](#phase-5-可选感知边界) | `6acf67f` |
| [Phase 6 最终验收](#phase-6-最终验收) | `216c395` |
| [F01 遥操作初始观测截止](#f01-遥操作初始观测截止) | `72cadcb` |
| [LeRobotDataset 离线对照](#lerobotdataset-离线对照) | `7bb6c4f` |

## 后续阶段的无硬件复核

下文 A–F 保留 Phase 0 当时的代码路径、失败项和修复建议。Phase 1A 已将预测期限传至邮箱、活跃目标、SDK 提交与 XHand CRC 重试，并补齐 HOME 提交前检查。对 `9ffc75d46690a2429b77f4a459f6ac82b615cb43` 独立复跑后，再在该基线上验证 Phase 1B 的提交及失败持久化。

| 测试组 | Phase 1A 通过 | Phase 1B 通过 |
|---|---:|---:|
| Policy rollout、Robot commands、xArm stop | 80 | 95 |
| CLI、runtime、试次意图与策略启动 | 58 | 62 |
| Recorder、数据导出与模型观测 | 44 | 48 |
| 跟踪后端 | 20 | 20 |
| 默认入口独立完整复跑 | **202** | **225** |

两次完整运行均为 0 失败、0 跳过。环境为 Linux x86-64、Conda `real_robot`、Python 3.10.20、pytest 9.1.1、NumPy 1.26.4、Ruckig 0.17.3、h5py 3.16.0，使用下文 D 的 pytest 环境变量与参数。Ruff 0.16.8 在两阶段的修改文件中均报告 XHand 断开清理的三处既有 BLE001；已与 `9ae13a2` 逐项核对。Phase 1B 复核还对生产代码及脚本运行了 mypy（含未标注函数体，94 个文件通过），离线构建 wheel 并逐文件核对了 82 个包内模块与标定文件。验证使用模拟 SDK、真实邮箱和文件输出，物理运动与停稳仍需真机测量。[提交失败记录](data.md#提交失败记录)

### Phase 5 可选感知边界

主仓库基线 `926a075b20bed10787e25371734de8543c13a24a`，修改前独立复跑 317 项通过。实际调用链仍由 checkpoint 观测字段决定。通用场景云使用 RGB-D 和场景点云 worker，手云使用实测关节、FK 和手模板。只有 `object_pointcloud` 进入任务资产和跟踪预检。模型构造及预热归 HOI worker，来源准入归 runtime，实验暂停与恢复归 Rollout。[部署协议](policy_deployment.md#hoi-暂停与恢复)

复现并修复三处边界问题。原标注脚本在复用检查前导入后端；现在全复用批次只比较任务模板和 Raw 标注。原部署准备可接受不存在的 Cutie 权重；现在在设备分配前报告具体路径。原读端允许缺失 `template/offsets` 的标注成功导出；现在读写端共用任务模板校验。离线逐行跟踪、短时保持与双向修补已集中到 perception.annotation，仍通过原有质量字段、保持行和修补序列记录来源。[标注与坐标](object_reconstruction.md)

在现有 Conda `real_robot` 中关闭 pytest 插件自动加载，各组独立运行。

| 验证组 | 通过 | 失败 | 跳过 | 未选中 |
|---|---:|---:|---:|---:|
| 基础无硬件 | 312 | 0 | 0 | 1 |
| 跨仓库 CPU 对照 | 1 | 0 | 0 | 0 |
| 可选感知后端 | 20 | 0 | 0 | 0 |
| 完整回归 | 333 | 0 | 0 | 0 |

另在独立 Python 进程及其子进程屏蔽 cordvip_geometry、Torch、dexmani_policy、Cutie、SAM2、FoundationPose 估计器和 Hunyuan 入口，基础组复跑 312 项通过。设备与策略模型使用替身，Ring、子进程退出、Raw/HDF5、Zarr、FK、点云变换及 CAD 采样使用实际实现。两份历史任务的标注在屏蔽后端时通过复用检查。复用与导出共用 HDF5 读取校验；每次复用只解码一次模板。复核 pnp_apple_banana 行索引 147 时，实测行相机时刻比保持点云来源晚 66.58776 ms，可视化现使用序列 1783 的原始时刻计算偏移。导入隔离仅覆盖本机已有安装。五个指定 CLI 和 visualize_episode 的帮助、run_policy 配置打印、两份历史标注的 visualize_episode --info 均通过；Ruff、主项目 mypy（97 个文件）及两处修改的后端模块静态检查通过。主项目与 cordvip_geometry 均完成离线 wheel 构建，分别核对 85 个和 13 个源码或标定文件，解包后成功导入 annotation 和 SceneTracker。[测试命令](../README.md)

环境为 Python 3.10.20、Torch 2.4.1+cu124、Transformers 4.48.0、SAM-2 1.0、nvdiffrast 0.4.0、trimesh 4.12.2、Open3D 0.19.0。cordvip_geometry 0.1.0 为当前仓库 editable 安装。FoundationPose++ 位于 `58aa7154`，内含 Cutie 1.0.0；12 个上游文件含本地修改，包括 Cutie、refinement、scoring 和 Kalman。Grounded-SAM-2 位于 `b7a9c29f`，Hunyuan3D 位于 `82920d64`，两者均保留本地补丁。跨仓库对照使用 editable dexmani_policy 0.1.0（`008a5329`）的 datasets/demonstration.py 和 deployment.py；验收时外部工作树另有 InteractionFlow 相关修改，上述两个对照文件与该 HEAD 一致。

当前进程的 `torch.cuda.is_available()` 为假，nvidia-smi 无法连接驱动。本阶段未执行真实 GPU 跟踪或机器人运动，跟踪精度、实时速度、现场停稳和闭环任务成功率仍需对应实验。

### Phase 4 特征计算与文件边界

模型线程堆叠历史，导出端读取有界块，两者均调用 `measured_features`；每个执行入口独占其 FK 实例。动作目标的 FK 在离线分段保持后单独计算。RGB 映射与相机模型字段共用 geometry.camera，在线缓存由 ObservationBuilder 持有。场景点云由 worker 或导出循环逐帧调用 PointCloudProcessor。导出和部署通过 `pointcloud_metadata` 记录实际使用的点云配置和滤波参数。64 MiB 是分块估算预算，进程内存还包含算子临时数组及库资源。[字段和真实文件验证](data.md#图像与模型输入)

#### 验收环境与源码

基线为 `3838eb3f5ef189102ee5f71fb694ed09e4acff47`，开始验证时主仓库工作树干净。以下结果在 Linux x86_64 的现有 Conda `real_robot` 中测得。

| 组件 | 实际版本 |
|---|---|
| 解释器与测试 | Python 3.10.20，pytest 9.1.1 |
| 数值、几何与控制 | NumPy 1.26.4，SciPy 1.15.3，Pinocchio 2.7.0，Ruckig 0.17.3，fpsample 0.3.3 |
| 图像与文件 | OpenCV 4.9.0（opencv-python 4.9.0.80），h5py 3.16.0，Zarr 2.18.3，PyAV 17.1.0 |
| 模型与检查工具 | Torch 2.4.1+cu124，Ruff 0.16.8，mypy 2.3.0 |

`dexmani_policy` 0.1.0 的 `direct_url.json` 指向 editable 安装。实际包入口为 `/home/zhanghaoyang/Desktop/dexmani_policy/dexmani_policy/__init__.py`。CPU 对照分别从同一包的 `datasets/demonstration.py` 和 `deployment.py` 导入训练和部署实现。该工作树 HEAD 为 `83faae2097a54b5b249406a035ffcec98b50e3f1`，验收和本次复核时均有未提交修改。

CordViP 适配包 `cordvip_geometry` 0.1.0 从主仓库 `third_party/cordvip_geometry` editable 安装。跟踪测试使用本地 `third_party/FoundationPose-plus-plus`，HEAD 为 `58aa7154de23ae86d542366858fc6bcca3b747b0`，其 Cutie 子目录的包元数据声明版本 1.0.0。该工作树含本地修改。

#### 回归与文件边界

从主仓库根目录运行以下配置，再执行表中各命令。每行都是独立运行，范围有重叠。

```bash
conda activate real_robot
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cross=tests/test_feature_roundtrip.py::test_training_and_runtime_consume_same_file_features
```

| 范围 | 命令 | 通过 | 失败 | 跳过 | 未选中 |
|---|---|---:|---:|---:|---:|
| Phase 4 定向 | `python -m pytest -q tests/test_feature_roundtrip.py tests/test_policy_observations.py tests/test_data_export.py tests/test_policy_startup.py` | 65 | 0 | 0 | 0 |
| 基础无硬件 | `python -m pytest -q --ignore=tests/test_pose_tracking.py --deselect="$cross"` | 296 | 0 | 0 | 1 |
| 跨仓库 CPU 对照 | `python -m pytest -q "$cross"` | 1 | 0 | 0 | 0 |
| 基础加跨仓库 | `python -m pytest -q --ignore=tests/test_pose_tracking.py` | 297 | 0 | 0 | 0 |
| 可选感知后端 | `python -m pytest -q tests/test_pose_tracking.py` | 20 | 0 | 0 | 0 |
| 完整回归 | `python -m pytest -q` | **317** | **0** | **0** | **0** |

基础组另在 pytest 主进程屏蔽 `dexmani_policy`、`torch`、`cordvip_geometry` 和 `cutie` 顶层导入后复跑，296 项通过，1 项未选中。

- **同源特征计算。** 在线观测和离线导出在相同输入上的共同字段逐元素相等。仅请求 `joint_state` 时，测试守卫确认相关路径无需相机、HOI 和几何资源。
- **真实文件往返。** 固定种子 42 的五行、两段合成 Raw 经 HDF5 / MP4 写入与读取，再导出 Zarr。夹具含非单位外参、非零畸变和 0.00025 m/count 深度尺度。在同一组解码像素和反馈上，在线特征与 Zarr 共同字段逐元素相等。测试分别核对实测关节的 FK 和按段保持的动作目标 FK，覆盖段首尚无提交的行。
- **训练与部署预处理。** 对照测试通过 DemonstrationDataset 获取训练样本，并直接从同一 Zarr 读取前两行送入部署预处理。五种字段组合在关闭训练增强的 CPU 路径上核对请求字段、完整批次形状、dtype 和全部张量值。临时从部署输出移除 `joint_state` 后复测，原断言通过，修订后的断言准确报告缺失字段。启动测试另行覆盖处理参数差异报告、云通道数或单位不兼容时在设备启动前拒绝，以及模型配对的场景云或 HOI 图像早于当行 Raw 相机帧的情况。

用 `python -m pytest -q -s tests/test_feature_roundtrip.py::test_decoded_features_and_codec_error` 对比原始 RGB 与编解码后的 RGB。保持深度及标定相同时，64×48 合成序列经 libx264 / yuv444p / CRF 18 往返的实测结果如下。

| 比较量 | 平均绝对误差 | 最大绝对误差 |
|---|---:|---:|
| 原始网格 RGB（0–255） | 5.05820313 | 33 |
| 针孔网格 RGB（0–255） | 3.19702691 | 30 |
| 场景云 XYZ（米） | 0 | 0 |
| 场景云 RGB（0–1） | 0.0153370091 | 0.0823529363 |

#### 静态检查、CLI 与打包

```bash
ruff check dexmani_real scripts tests
mypy --explicit-package-bases --ignore-missing-imports --check-untyped-defs dexmani_real scripts
python scripts/export_zarr.py --help
python scripts/run_policy.py --help
python scripts/run_policy.py --print-config
python scripts/visualize_episode.py --help
```

Ruff 通过，mypy 检查 96 个源文件通过。四项 CLI 命令均返回 0。三个帮助入口在参数解析时退出，配置打印分支在导入 `PolicySession` 前返回；这些路径均未连接设备或执行模型推理。

离线构建得到 `dexmani_real-0.0.1-py3-none-any.whl`。包内 84 个项目文件（含 `perception/features.py`）的集合及字节内容与工作树逐项相符。从临时工作目录以 `python -I` 加载解包的项目包并复核相关模块的来源。

```bash
(
  set -e
  repo=$PWD
  wheel_dir=$(mktemp -d)
  python -m pip wheel --no-index --no-deps --no-build-isolation . --wheel-dir "$wheel_dir"
  cd "$wheel_dir"
  python -I - "$repo" <<'PYTHON'
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

repo = Path(sys.argv[1])
files = set(subprocess.check_output(["git", "ls-files", "dexmani_real"], cwd=repo, text=True).splitlines())
root = Path.cwd() / "unpacked"
wheel, = Path.cwd().glob("*.whl")
with ZipFile(wheel) as archive:
    assert {n for n in archive.namelist() if n.startswith("dexmani_real/") and not n.endswith("/")} == files
    for name in files:
        assert archive.read(name) == (repo / name).read_bytes(), name
    archive.extractall(root)

sys.path.insert(0, str(root))
for suffix in ("perception.features", "perception.pointcloud", "data.export", "geometry.camera",
               "deployment.observation", "deployment.inference", "deployment.preflight", "deployment.session"):
    module = import_module("dexmani_real." + suffix)
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
PYTHON
)
```

Phase 4 无硬件验收通过，无未解决的离线阻塞项。结论限于已记录环境、文件样本和预处理边界。现场标定、传感来源与有损编码均会影响实际输入分布。真实模型表现、真机性能及仓库外资产与设备的独立运行仍待验证。

## A. 实际调用链及所有权

```mermaid
flowchart TD
    V[VR worker] --> R[SensorChannels / SharedRing]
    C[RealSense worker] --> R
    R --> P[按需启动的场景点云或 HOI worker]
    P --> R
    R --> O[runtime.read_observation]
    AR[xarm-owner 单进程 / Ruckig / xArm SDK] -->|反馈快照| O
    XH[主线程 XHand I/O 与反馈缓存] -->|关节及逐指触觉| O
    O --> T[run_teleop / TeleopLoop]
    T --> VM[VRController / 手重定向 / ActionMapper]
    VM --> B[Robot.send_action]
    K[KeyboardTeleop / CartesianJog / IKSolver] --> B
    O --> S[PolicySession / Rollout]
    S -->|投影与观测历史| M[PolicyWorker 单线程 / ObservationBuilder.build / dexmani_policy]
    M -->|预测序列| Q[Rollout 选槽、接续、检查期限]
    Q --> AM[ActionMapper / RobotCommand]
    AM --> B
    B -->|先发布臂邮箱| AR
    B -->|随后提交手目标| XH
    T --> W[EpisodeRecorder / writer 线程]
    S --> W
    W --> RAW[暂存 Raw / 收尾发布]
    RAW --> RR[RawReader]
    RR --> Z[export_zarr / 分段派生训练特征 / 暂存发布]
    RR --> RP[run_replay 中 load_trajectory 校验连续段]
    RP --> B
```

| 入口 | 实际执行边界 |
|---|---|
| VR / 键盘 | `scripts/collect_teleop.py → run_teleop → TeleopLoop`。有效腕部与手部观测形成候选目标，提交成功后更新控制参考。键盘单独由 `scripts/keyboard_teleop.py → KeyboardTeleop → CartesianJog` 点动，可发仅含臂目标或 hold 的命令。[VR 提交](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/teleop/loop.py#L473) · [点动](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/teleop/keyboard.py#L246) |
| Policy | `scripts/run_policy.py → PolicySession → Rollout`。会话管理设备、模型与试次；每段拥有历史、预测窗口和游标。策略线程串行预热、预测、关闭；主线程轮询就绪结果。joint 路径检查关节目标，eef 路径还要做 IK。HOI 暂停清空历史、动作及 IK 参考。[准备](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/session.py#L208) · [模型线程](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/inference.py#L18) · [动作转换](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L517) |
| Replay / HOME | `scripts/replay_episode.py → run_replay → load_trajectory` 先校验 Raw 段与限位，再连接设备、检查起点差、逐行提交。播放末尾停稳后留驻，操作者可另行选择 HOME。组合回位经碰撞检查及独立取消流程。[回放](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/replay/run.py#L42) · [起点校验](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/replay/run.py#L93) · [HOME](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/home.py#L10) |
| Data | `EpisodeRecorder.append → RawWriter → finish → publish`。Raw 分列存储实测状态与完整提交目标。Teleop 记录成功提交行，Policy 在等待预测时可写无新目标的行。`scripts/export_zarr.py → export_zarr → RawReader` 在每段内以最近完整目标填充，缺目标的段首取该行实测值；Replay 要求所选段的每行目标完整。[编码](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/data/raw.py#L104) · [分段填充](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/data/export.py#L293) · [原始目标回放](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/replay/trajectory.py#L33) |

相机使用生产者首次接收各通道帧的主机单调时刻，组合帧取较早值。VR 保留接收时间与序列；臂、手使用主动查询起点，触觉缓存保留逐指最后有效的查询时间，Raw 记录每类触觉最老来源时间。控制 tick 与观测组装另有时间列。当时的证据支持主机时钟上的新鲜度判断，硬件曝光与多设备同步误差仍未知。[相机](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/sensor/realsense.py#L151) · [VR](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/sensor/vr.py#L234) · [臂](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xarm7/worker.py#L74) · [手](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xhand/driver.py#L440) · [Raw 时间编码](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/data/raw.py#L123)

关节列按 xArm 7 轴与 XHand SDK 12 轴顺序存储，单位 rad；Raw 目标保留 float64，Canonical 的 joint_state 与 action 为 19 维 float32。末端位姿编码为 XYZ 加列序 rot6d。相机深度保留 uint16 计数与每计数米数，点云按相机尺度转换为米，再变换至 xArm 基座系。在线与离线对照使用同一快照比较字段、shape、dtype 与逐元素数值；该测试没有覆盖真实 checkpoint 内部的后续归一化。[动作与状态](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/data/export.py#L224) · [位姿编码](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/geometry/pose.py#L95) · [点云](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/perception/pointcloud.py#L124)

取消代次阻止旧试次在普通 stop 清除后再次提交；急停信号独立锁存。Robot.stop 首先置位停止，主进程在需要时提交手部保持，臂 owner 另行处理 SDK 停止并以连续新鲜反馈的速度、位置漂移及驻留时长确认停稳。XHand hold 以新鲜实测位置为目标并检查写入回执。对手指的后续静止状态，当前接口没有等价的驻留测量。[取消状态](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/runtime/state.py#L44) · [Robot.stop](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/system.py#L408) · [臂停稳条件](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xarm7/worker.py#L125) · [手部保持](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xhand/driver.py#L560)

## B. 架构问题与假设裁决

| 问题 | 文件及行号 | 证据 | 影响 | 建议 | 优先级 |
|---|---|---|---|---|---|
| 已复现：预测期限在提交边界丢失 | [rollout.py:684](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L684) · [protocol.py:73](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xarm7/protocol.py#L73) | 三种模式在映射后检查计划，再传递独立的两秒租期。选取动作后推进模拟时钟，真实邮箱在预测截止时和截止后 1 ns 均接纳 | 旧目标可能首次进入 owner 执行链。测试观测到邮箱发布，未观察机械运动 | 首个独立修复见 E | 高 |
| 已复现：部分提交无法从常规录制结果还原 | [system.py:286](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/system.py#L286) · [loop.py:563](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/teleop/loop.py#L563) · [rollout.py:687](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L687) | 手写入前超时、手回执未知、双设备提交后服务检查失败均能发生在臂发布后；Robot 锁存停止并传播原错。调用方仅在正常返回后取得臂发布时间。手回执未知的测试中，两类调用方都未追加完整 Raw 行 | 终段原因可见，最后一次分设备目标及提交阶段缺少常规记录。可选 timing 能补充臂发布证据 | 单独设计故障记录，分别保留臂发布、手写入前拒绝、手结果未知和已获手回执。训练与回放继续只消费完整动作 | 高 |
| 已确认：基准提交删除项目测试 | Git `7bb6c4f → 1294eff` 的 `tests/` | 同一次提交删除九个文件。原用例直接对当前代码运行，121 通过、9 失败 | 仅检出基准无法重跑已有实验保障 | 本阶段恢复并适配，见 D | 高，已建立基线 |
| 已确认：Recorder 收尾协议重复 | [loop.py:156](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/teleop/loop.py#L156) · [rollout.py:170](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L170) | 两处冻结 discard、轮询 finish、读 writer_pending、释放 recorder、传播首错 | 超时或部分关闭的处置需要成对维护 | Phase 2 首选合并此协议，Teleop 声音和 Policy 结果归属各自业务 | 中 |
| 已确认耦合；移出服务检查的安全性待验证 | [system.py:88](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/system.py#L88) · [xhand/driver.py:515](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xhand/driver.py#L515) · [replay/run.py:84](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/replay/run.py#L84) | Robot 接收会话健康回调，臂发布前、手写入及 CRC 重试时均可中止。runtime 使用设备异常和反馈，Robot 也读取会话信号 | 仅上移至 tick 开头会扩大副作用之间的故障响应窗口 | Phase 1 另项核实最晚中断点；现阶段保留回调 | 中 |
| 已确认：调度、HOI 恢复和录制共享 Rollout 状态 | [rollout.py:421](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L421) · [rollout.py:569](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L569) · [rollout.py:651](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L651) | 接续依赖时钟与提交进度，恢复还涉及物理 hold、观测准入、Raw 分段 | 测接续必须组装试次对象；直接拆开容易错算 RTC 进度 | Phase 3 以选中动作、已提交步数、过期和清空为边界提取调度 | 中 |
| 已核查：普通策略强制依赖 HOI 的假设未成立 | [session.py:227](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/session.py#L227) · [session.py:332](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/session.py#L332) · [runtime/observation.py:144](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/runtime/observation.py#L144) | 屏蔽 CordViP 模块且不提供 task_dir，joint/RGB 模拟 checkpoint 均完成资源准备。worker 启动有 needs.hoi 条件 | 通用流程仍含 HOI 分支，试次隔离有独立行为价值 | 保留按需启动与旧结果过滤，Phase 5 再收拢恢复逻辑 | 低 |

## C. 复杂度与规则

| 模块 | 必要复杂度 | 重复复杂度 | 建议 |
|---|---|---|---|
| robot / control | 单 owner、覆盖邮箱、主线程独占 XHand、Ruckig、限位、反馈年龄、停止确认 | 各调用方对组合提交成功后的处理相似，故障状态表达不足 | 保护 SDK 边界和原异常，设备确认、目标发布与实测值分别表达 |
| runtime / teleop / deployment | 键盘异步锁存、取消代次、急停、discard 冻结、在途资源关闭 | 共同的录制收尾；启动和运行准入仅部分相同 | 合并前先对照收尾断言；保留 VR 锚点和 checkpoint 预热各自的启动时序 |
| deployment / perception | Sync 按成功提交推进，Async 按槽偏移，RTC 按提交进度接续；共享观测、HOI 请求边界与来源新鲜度 | HOI 暂停同时操作调度、历史和录制状态 | 先固定接续与恢复行为，再隔离可选 baseline |
| data / observation | 段边界、来源时钟、独立写线程、暂存发布、拒绝坏 episode | 在线与离线分支均需维护字段语义，尚无证据表明应全部合并 | 以同输入的 dtype、shape、数值对照保护几何、触觉及相机预处理 |

基准版 `AGENTS.md` 的原地修改是偏好；同版也允许必要的结构调整、真实风险校验和资源释放。缓存目录规则属于工具设置。Git 差异不能证明这些条款导致历史测试被删。用户当前版本明确支持行为测试与必要重构，本次保留已有编辑。

## D. 可重复测试基线

本地 `real_robot` 环境为 Python 3.10.20、pytest 9.1.1、NumPy 1.26.4、Ruckig 0.17.3、h5py 3.16.0、PyAV 17.1.0、Zarr 2.18.3、Pinocchio 2.7.0、fpsample 0.3.3。可选感知组使用仓库的 CordViP 源码、本地 FoundationPose++/Cutie 代码及 Torch 2.4.1+cu124；本次验证使用合成输入与替身。模型预测、SDK、键盘和传感采集均未连接真实设备或模型服务。

| 来源与处置 | 实际验证内容 |
|---|---|
| `7bb6c4f` 恢复 `test_cli_shutdown`、`test_trial_intent`、`test_recorder` | CLI 后台超时的退出条件，停止/丢弃锁存，writer 成功、空段、丢弃、截断、写满、发布失败与首错保留 |
| 恢复并扩充 `test_runtime`、`test_policy_startup`、`test_policy_rollout` | 设备或监听器失效、关闭中断、预热准入、同步/异步/RTC 接续、清 stop 后旧计划仍被拒绝；覆盖普通策略无 HOI 准备、真实 Robot 提交的邮箱期限、停止后晚到预测的回收、臂手部分提交后的录制与收尾前的 RTC 游标及 IK 参考 |
| 恢复并扩充 `test_data_export`、`test_policy_observations` | Raw → Zarr 整段回滚、输出写失败、段内补动作；同输入、各字段组合的在线离线数值对照。新增 Replay 只读取所选段原始目标、缓存延迟后的 Raw 来源时间检查与无需跟踪后端的 HOI 读端隔离测试 |
| 适配 `test_pose_tracking` | 历史试跑的九个失败均出在旧夹具：七个缺少对象状态表、一个按字符串调用批量掩码 API、一个返回 tuple。适配后继续检查候选拒绝、掩码、健康对象隔离、恢复及跨 episode 发布；后端组 20 项均通过 |
| 据 `36861b6:tests/test_xarm_stop.py` 移植停稳场景，新建 `test_robot_commands` 和共享设备夹具 | 模拟 SDK 连接真实控制逻辑、Pipe 与邮箱。验证关节限位、命令复制、覆盖、取消后清空、停稳驻留、位置漂移、速度超限、陈旧反馈、回复丢失、断连错误、XHand hold 及时与迟到回执及三类部分提交（分别从刚连接与保持成功的设备状态开始） |

从仓库根目录激活现有 `real_robot` 环境后运行。pytest 默认收集目录设为 `tests`，避免把本机第三方源码树中的上游测试计入基线。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider --tb=line tests/test_{cli_shutdown,runtime,trial_intent,policy_startup,policy_rollout,robot_commands,xarm_stop}.py
python -m pytest -q -p no:cacheprovider --tb=line tests/test_{recorder,data_export,policy_observations}.py
python -m pytest -q -p no:cacheprovider --tb=line tests/test_pose_tracking.py
python -m pytest -q -p no:cacheprovider --tb=line
```

| 组 | 收集 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|---:|
| 核心控制、策略、生命周期、CLI | 114 | 108 | 6 | 0 |
| 离线数据、在线/离线对照与 HOI 读端 | 44 | 44 | 0 | 0 |
| 可选跟踪后端与 HOI worker | 20 | 20 | 0 | 0 |
| 默认入口完整复跑 | **178** | **172** | **6** | **0** |

屏蔽 `cordvip_geometry` 导入并排除跟踪后端测试文件后，普通入口的 158 项仍可收集，152 项通过，仅余同一组六项期限失败。测试目录通过 Ruff。对生产代码、脚本和测试运行 Ruff，另有七处既有的宽泛异常捕获（BLE001）。mypy 默认函数体检查覆盖范围下，106 个文件未报错，未标注函数体未作完整类型检查。离线 wheel 构建通过，并核对了包内 Python 源文件和标定 JSON。

六个失败来自同一个行为测试 `test_prediction_deadline_at_mailbox`。模拟时钟在最后一次计划检查后推进，预测截止于 1,000,001,000 ns，邮箱收到的期限为 3,000,000,000 ns。截止前 1 ns 的三项均通过，恰好截止和晚 1 ns 的六项均观察到邮箱接纳。设备提交边界应抛出的 `CommandExpired` 未发生，pytest 返回 1。这六项保留为下一阶段的验收断言。

部分提交用例运行通过表示成功复现当前故障处置。臂发布后手写前拒绝、回执未知，以及收到手回执后服务故障，均可锁存停止并保留原异常。手部回执未知时要求刷新反馈；Teleop 没有推进控制参考，RTC 没有将该步作为完整提交记录。以上证据止于主机软件边界。

## E. Phase 1 首个独立任务与验收

在 [deployment/rollout.py:687](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/deployment/rollout.py#L687) 对模型动作使用 `min(plan.deadline_ns, now + COMMAND_LEASE_NS)`。复用 [Robot.send_action](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/system.py#L272)、[ArmChannels.publish_goal](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xarm7/protocol.py#L73) 和 [owner 伺服前检查](https://github.com/haoyangzhanglab/dexmani_real/blob/1294effef1fc31b4854758bc5b6b554cb3c26019/dexmani_real/robot/xarm7/worker.py#L308)。对端已接受绝对单调时钟期限，这个问题可在现有接口内修正。

| 风险 | 独立验收条件 |
|---|---|
| 最后一个合法目标的活跃租期也会缩短，可能改变接续时的停止行为 | 三模式均准许截止前发布、拒绝等于或超过截止的首次发布；固定动作序列验证及时接续和晚到预测。owner 遇到新有效目标可接续，仅有过期目标时停止 |
| 臂发布后手部重试跨过期限 | 模拟手 SDK 发送前超时、CRC 重试或迟到回执。验证无过期重发、未知结果触发刷新、原错可见、停止锁存，不追加完整 Raw 目标或推进提交游标 |
| 把安全边界修改误扩展到其他业务 | 回归 Teleop、Replay、键盘 hold、会话取消、观测与导出；完整测试基线修复后复跑。部分提交的结构化故障记录独立审查 |

### 待人工评估的硬件项目

| 目的 | 建议操作范围 | 风险与当前验证限制 |
|---|---|---|
| 量化 xArm 软件停止、急停请求和机械停稳的时间差 | 后续获准后，在受限空载动作内分别采集停止请求、控制器回执和连续速度/位置反馈 | 真实制动距离与控制器上报延迟未知；软件急停锁存仅验证到 SDK 边界 |
| 验证 XHand 保持和臂手不同步窗口 | 后续专项试验先用无接触姿态对照保持回执与后续位置反馈，分别记录臂发布时间和设备反馈 | 回执不能证明指节静止；可能残留运动或夹持，不在真实操作中刻意制造通信故障 |
| 核实传感同步与推理时延 | 先做被动采集，对照来源帧、接收时间和重复读取；再对真实 checkpoint 单独验证输入、延迟及过期分布 | 合成数据验证了字段语义，未测相机曝光时刻、硬件时钟偏移、真实推理或 GPU 跟踪性能 |

## F. 审查结论

基准最严重的三项依次为预测期限在设备提交边界丢失、部分提交的最后一次设备副作用难以追溯、历史回归门槛随测试目录被删除。第三项已在本工作树建立可运行基线，前两项保留供人工审查。优先可合并的是录制收尾协议。单 owner、Ruckig、SharedRing、来源时间、独立推理、取消代次、臂的实测停稳与可追溯发布具有明确的运行职责。

## Phase 1D 控制契约与验收

审查起点是干净的 `main`，HEAD 与本地 `origin/main` 均为 `60557a2b32038eec347fb2a30e5b23758254bda3`。以下是当前实现；上文 A–F 保留历史基准。入口表给出业务特有检查及适用的公共边界，下一表给出这些边界检查的对象、位置、失败行为和离线证据。各入口调用 `send_action` 时继承公共提交、授权与时效检查；只有臂位置命令和臂保持进入流式 Ruckig，只有请求手位置的分支进入手写入/CRC 重试。单执行器入口的臂手部分提交为 N/A，但单设备交付仍可能未知。流式动作成功返回时没有逐目标实测到位确认；有专项到位或驻留判据的入口在表中单列。所有到位、停稳的测试结果均使用合成反馈。

### 从入口到设备

| 控制入口及实际写入路径 | 目标、来源与专有检查 | 失败行为、N/A 及证据 |
|---|---|---|
| VR → `TeleopLoop.execute_control_step` → `VRController.compute_target` → `Robot.send_action` → 臂邮箱和启用的手 SDK | 腕相对运动映射到基座系，手部启用时重定向；过期或跨连接观测终段。目标位置投影、局部 IK 速限、最终 FK 验收。新租约始于本次 control tick。 | 首次无解不发布；后续拒解只可复用上一完整命令和原截止。复用成功会登记本次提交，不采用被拒的 EEF 目标。部分提交不更新锚点。普通流式几何检测缺失。[VR 映射](../dexmani_real/teleop/vr.py) · [入口测试](../tests/test_runtime.py) |
| Keyboard → `CartesianJog.step/propose` → `send_action` → 臂邮箱 | 基于已提交解的 FK 增量点动，位置限制在带命令余量的工作空间。解算前后检查反馈和按键；目标或制动均用本次提交时刻加点动租期。 | 松键、按键改变或无可接受候选时发 arm hold，清点动参考；反馈失效中断。点动位移无手目标、无历史预测时钟；准备/HOME 单独处理。按键快照没有传感器采样时间。[实现](../dexmani_real/teleop/keyboard.py) · [离线点动](../tests/test_motion_control.py) |
| Camera Calibration → `CameraCalibrator.start` 安装候选检查 → 同一 CartesianJog → 臂邮箱 | 禁用手通信；使用配置 HOME 手型、静态盒、零碰撞余量，未传入桌面。仅检查 IK 候选。相机用于预览和停稳采样。 | 目标相交转为 arm hold。路径中间连杆位置和实物手型未获验证；操作前需拆手或固定至配置姿态。[实现](../dexmani_real/utils/camera_calibrate/interactive.py) · [实际静态盒测试](../tests/test_motion_control.py) |
| Joint Policy → preflight → `Rollout.prepare_command` → `map_joint` → `send_action` → 臂、手 | preflight 要求手启用、19 维；J1–J7 裁剪至操作范围；12 维绝对手目标校验。模型输入及设备反馈在提交前复核。 | 拒绝越界手目标并终段；EEF 工作空间和 IK 速限 N/A，输入是关节角。关节裁剪只改变映射结果，Raw 记录实际完整提交的目标。[preflight](../dexmani_real/deployment/preflight.py) · [真实映射至邮箱测试](../tests/test_policy_rollout.py) |
| EEF Policy → 同一 Rollout → `map_eef` → `send_action` → 臂、手 | 21 维，基座系 XYZ 米、列序 rot6d、手部 12 个 rad。旋转基退化会拒绝。位置按 workspace 投影；IK 在操作范围和上一提交的步长界内求局部解，用 FK 与工作空间容差验收。 | 无合格解终段，臂手均无新提交。完整成功后才可提交 IK 参考。对关节路径中间的 EEF、其他连杆无工作空间保证。[映射](../dexmani_real/control/actions.py) · [IK](../dexmani_real/control/ik.py) · [入口测试](../tests/test_policy_rollout.py) |
| 两类 Policy 的 Sync / Async / RTC → `Rollout.step_control` | 预测沿用请求槽计算出的绝对截止；选取、映射后检查，以预测截止与本次命令租约的较早者发布。Sync/RTC 使用已提交进度，Async 按槽选取。HOI 暂停可单独请求臂制动。 | 截止边界关闭，过期预测不能继续提交；臂已发布、手失败也不能推进 RTC cursor 或 IK 参考。终段可清理上下文。切换模式无新增运动限位。[调度](../dexmani_real/deployment/rollout.py) · [三模式边界测试](../tests/test_policy_rollout.py) |
| Replay → `load_trajectory` → `run` → `send_action` → 臂、手 | RawReader 核对时间、段、字段顺序、单位、形状及存储 dtype；逐行拒绝缺失、非有限、操作越界目标。首行与新鲜臂手反馈最大误差各不得超过 10°。按记录控制频率重放，租约从本次行截止与提交时刻的较晚者起算。 | 不补行、不裁剪。预测时效、IK、EEF N/A，来源为已保存绝对目标。末行等待 0.5 s 后 stop；单纯等待不证明逐行到位。[逐行校验](../dexmani_real/replay/trajectory.py) · [执行](../dexmani_real/replay/run.py) · [Raw 测试](../tests/test_data_export.py) · [入口测试](../tests/test_runtime.py) |
| Hand HOME → `home_robot/home_hand` → `send_hand_home` → `send_position` | 初始臂停稳后，操作限位内 HOME，逐轴输出上限 min(配置值,150)。10 s 绝对期限与手反馈有效期取早；累计读写过流，持续三周期中止。实际位置容差内需递增样本、漂移检查和驻留。 | 告警、超时或取消按原原因退出并执行停止。已尝试写入的保持使用原输出上限。手部动作不经过臂 Ruckig 或几何路径检查；组合模型在其后用于臂规划。[回位](../dexmani_real/robot/home.py) · [测量与过流测试](../tests/test_robot_commands.py) |
| Arm HOME → `_plan_home` → `ArmProcess.home` → owner → `XArm7.servo` | 初始停稳复核；臂的 60 s 预算含规划与执行。Ruckig 离线轨迹验极值，沿曲线的伺服点及细分点验自碰撞、配置盒、可选桌面。手启用时固定在回位确认的实测锚点，并在臂执行时检查手反馈时间；禁用时使用配置 HOME 手型。已在容差内只验当前姿态。 | 拒绝碰撞在臂写前，先前的手回位可能已执行。owner 再验参考数组、终点、实测起点、手臂反馈和每点时限；超期不追赶。运动段末验实测目标、速度和驻留，父进程复核并最终停止。外部预测及在线 IK N/A。[规划](../dexmani_real/robot/home.py) · [owner 与真实模型测试](../tests/test_xarm_stop.py) |
| Arm Hold → `RobotCommand(arm_hold=True)` → 邮箱 → `ArmTrajectory.step(None)` → servo | 从当前参考状态独立制动各轴至零速；继续受关节位置极值、速度、加速度、jerk、反馈与租约约束。 | 无新位置目标、IK 和到位验收，流式几何检查缺失。SDK 成功后仍须另行观测实际停稳。[参考轨迹](../dexmani_real/robot/xarm7/trajectory.py) · [换目标与制动测试](../tests/test_motion_control.py) |
| Hand Hold → `Robot.hold_hand` → `XHand.hold` → SDK | 使用可信反馈，必要时主动刷新；实测参考经过有限值和额定边界处理，不要求落在实验动作范围内。保持沿用待确认输出上限，受保持反馈期限约束。 | 显式保持请求在写前即承担义务；缺反馈、取消或未确认会留待收尾。成功只确认及时写回执。预测、臂轨迹和几何 N/A。[驱动](../dexmani_real/robot/xhand/driver.py) · [保持及部分提交测试](../tests/test_robot_commands.py) |
| 独立 XHand Diagnostic → `action_sequence/execute_action` → XHand 驱动 | 预设角度转 rad 后验操作限位，读取新反馈，动作期限与反馈期取早。独立监听 SIGINT/SIGTERM；用递增实测样本确认到位，停留中继续读反馈。 | 只从实际尝试写入开始承担退出保持；失败继续尝试断开。N/A 为 Robot 会话授权、臂、EEF、预测及 Episode；单设备仍可能未知交付。`--read-only` 会连接设备。[实现](../scripts/tools/control_xhand.py) · [取消测试](../tests/test_robot_commands.py) |
| Stop / Close → `Robot.stop/close` → owner `set_state(4)`、读取臂反馈，按义务保持手并释放设备 | stop 先置位，按需保持手，再等 SDK 停止及实测停稳。close 在有臂义务时先确认停稳，再保持手、关闭 owner/管道并断开手。停止后允许反馈服务。 | 失去停稳或保持确认则报告失败；异常不跳过其余资源清理，释放失败时保留句柄。N/A 为新动作输入、IK、预测、流式租约及新轨迹规划。无手或无保持义务时不写手。[Robot](../dexmani_real/robot/system.py) · [停止、急停竞争与释放测试](../tests/test_xarm_stop.py) |

### 公共检查位置与验证边界

| 约束 | 实际位置与检查对象 | 失败行为与证据 |
|---|---|---|
| Shape、dtype、finite、顺序与单位 | `RobotCommand` 复制为只读 float64；`Robot._validate_command` 在任一设备发布前验证所有请求目标。臂为 (7,) J1–J7，手为 (12,) SDK ID 顺序，均为绝对 rad；SDK 伺服显式使用 rad。数组按约定解释，无法从数值识别人为调换关节或把度当作 rad。 | 转换、形状、非有限值或操作越界失败，无本次运动写入。配置的实验区间必须在项目型号 XS1305 和右手额定范围内；模型按实际关节名映射。标定和诊断手型另按各自入口处理。[型号与顺序](../dexmani_real/robot/model.py) · [命令与校验](../dexmani_real/robot/commands.py) · [设备测试](../tests/test_robot_commands.py) |
| IK 目标速率与参考轨迹 | `prepare_reference` 以成功提交时间计算 h，最多一个控制周期；`IKSolver.bounds` 限制相邻关节目标变化。臂 owner 另用 Ruckig 从上一参考状态重新规划。速度、加速度、jerk 是参考约束；新轨迹由 `validate_extrema` 检查制动段和各多项式段内的位置极值，逐点再查有限值与位置。 | 即使终点合法，制动极值越界仍拒绝。设备侧检查 cached mode/state，再以 `set_servo_angle_j` 交付；反馈查询检测控制器错误。真实跟踪误差和执行周期待测。[真实算法测试](../tests/test_motion_control.py) · [owner 测试](../tests/test_xarm_stop.py) |
| 软件几何、控制器碰撞保护 | HOME 为模型路径采样，标定为候选点。组合模型排除手内几何对及 SRDF 禁用对。桌面只检查运动网格；静态盒来自配置。普通流式控制没有软件几何拒绝。驱动首次准备时仅在显式配置时设置碰撞灵敏度，并检查调用返回码。 | 模型拒绝只约束检查过的姿态。手锚点、模型精度、安装、几何排除和现场障碍限制覆盖范围。没有连续全机器人或动态障碍保证。默认 None 保留控制器现值，0 关闭对应碰撞检测；无实际值回读，现场必须核实。控制器上报错误由 owner 传播。[几何实现](../dexmani_real/control/collision.py) · [驱动](../dexmani_real/robot/xarm7/driver.py) · [厂家对 0 的定义](https://docs.ufactory.cc/zhHans/user_manual/ufactoryStudio/2.glossary.html) |
| 来源、观测与控制时间 | VR 用主机接收时间，要求腕和 landmarks 时取较早者；相机以所用帧的主机接收时间判龄；臂与手以主动查询起点作为主机来源时间，手触觉逐指保留更新时间。派生视觉数据沿用来源相机身份。读取快照前记 control tick，读取后记 observation time。 | `sample_is_fresh` 要求正的非未来来源时间且年龄严格小于预算。缓存重读不续期；按本入口所需来源拒绝、暂停或终段。设备采样到主机的延迟仍未知。[观测](../dexmani_real/runtime/observation.py) · [缓存与 Raw 时间测试](../tests/test_policy_observations.py) |
| 预测期限、命令租约、发布与 SDK | 主机单调时钟；邮箱取锁后检查 expires_ns 并记录 published_ns，最新目标覆盖未消费目标。owner 在算轨迹前和 SDK 边界检查停止、期限与臂反馈。手的首次写、CRC 重试及回执处理共用原绝对期限和提交所依据的反馈期限。 | 等于截止即失效。已开始调用仍可能迟到，超期不能撤销该次写入。2 s 公共租约用于 Policy/Replay，其他入口按表中自己的期限；机械停止延迟无法由租约推算。[邮箱](../dexmani_real/robot/xarm7/protocol.py) · [三模式 ±1 ns](../tests/test_policy_rollout.py) · [手部期限](../tests/test_robot_commands.py) |
| 权限、取消与故障 | `MotionAuthority` 唯一持有父流程取消代次、退出和共享 stop/emergency；SessionState 仅组合授权并持有试次丢弃意图。普通撤权增加代次；当前代次可在普通停止时准备。resume 等 SDK 停止、清邮箱、锁内重查代次；急停独立先锁存。 | 旧代次拒绝，普通停止无法清急停；生命周期普通取消要确认停止并消费本次回复，无法完成即关闭 owner。健康检查优先传播设备或服务故障。独立诊断的本地取消见入口表。[授权](../dexmani_real/runtime/state.py) · [父进程](../dexmani_real/robot/xarm7/process.py) · [代次与迟到回复验证](../tests/test_xarm_stop.py) |
| 部分提交与科研记录 | Robot 依次验证、发布臂、写手、复查健康，保存本次 sequence、臂发布时间与手逐次回执。写前拒绝保留原有保持/刷新义务，未知写入要求刷新并使用相应输出上限保持。 | 邮箱发布、SDK 回复、到位分别成立。失败回调关联本 Episode 的 Sidecar 或运行结果；部分及未知交付不形成完整 Raw Action，失败不推进控制参考。次级诊断中断锁存急停并保留原控制故障。未录制的工具无 Episode 文件义务。[落盘契约](data.md#提交失败记录) · [录制测试](../tests/test_recorder.py) · [策略实文件测试](../tests/test_policy_rollout.py) |
| 停稳与保持确认 | `ArmController.wait_settled` 检查连续新鲜的实测位置、速度、相邻样本间隔和驻留；HOME 执行段另有目标容差。前一查询起点到本次查询完成必须仍在反馈预算内。驻留从首个合格查询完成到后续查询开始计量，停稳时间戳取最终合格反馈的查询起点。手保持只确认及时 SDK 回执；手 HOME 有额外实测驻留。 | 停止 SDK 成功但漂移、速度过高、反馈中断或超时均不能确认停稳。PREPARE/HOME 发生反馈间断时结束该操作并停止。该时间戳仅界定观测，物理速度首次降到阈值的时刻仍有采样不确定度。[停稳逻辑](../dexmani_real/robot/xarm7/worker.py) · [回归](../tests/test_xarm_stop.py) |

**证据范围。** 所列路径均已查到 SDK 调用或资源释放点。入口测试在模型服务、VR 设备、键盘、GUI 或 SDK 处使用替身；其中几何拒绝、Ruckig、邮箱/Pipe 和 Raw 文件另有实际算法或数据结构的行为断言。模型排除对、灵敏度设置分支以及 SDK 对返回码的解释来自源码和厂商说明。站位、负载、接触、手型漂移、硬件停稳与实时性仍属待测。离线验证覆盖代表性边界，不能穷举所有姿态。

### 实际修改与验证记录

**已确认并修复的实现错误**

1. `robot/xhand/driver.py` 的发现循环可能一次都不执行。仅初始化局部发现列表。模拟时钟在首次判断时到期，修复前 4 个发现用例中 3 通过、1 失败，异常为 `UnboundLocalError`；修复后得到连接阶段的 `XHandError(code=-1)`、空发现列表以及恰好一次句柄关闭。其他用例验证发现及首帧成功、未发现直至超时、SDK 原异常传播。
2. `robot/xarm7/worker.py` 的驻留判定此前只在显式停止时检查相邻反馈间隔。默认配置下，两次等位零速的即时查询之间若暂停 460 ms，PREPARE 和 Arm HOME 均可通过 300 ms 的驻留判定，中间没有观测。两个反例在原实现上均失败。去掉该检查的阶段限定后，间隔超出现有反馈时效预算会报告 `FeedbackUnavailable`，owner 终止操作并停止。此改动影响驻留准入；连续反馈、轨迹参数和策略动作映射沿用原值。
3. 臂 SDK 查询被中断时，owner 的 finally 曾把上一帧的有效来源时间重新发布。现在在开始查询时清零时间戳，位置和速度均取得后才标记有效。若发布锁正被占用，读端可能暂时保留上一快照，仍须检查来源年龄和 owner 故障。
4. 关闭时臂进程若已退出，父进程曾把旧的停稳完成事件直接当作当前确认。读取结果时现在复核本停止周期的成功状态和末次停稳反馈的年龄，过期会报告失败，设备和 IPC 资源继续回收。

`SessionState` 的试次丢弃锁存、手部保持输出上限、手写未知后的刷新义务和目标/轨迹两层校验都有独立可观测作用。本阶段没有删除这些机制。入口时间、clip/reject 以及是否做几何检查的业务差异见上表；没有引入新的共享状态或碰撞服务。

| 修改文件（相对仓库根） | 增量证据 |
|---|---|
| `dexmani_real/robot/xarm7/{worker,process}.py` | 校验驻留连续性，发布时标记中断的查询，在父进程确认停稳结果时复核末次反馈时效。 |
| `dexmani_real/robot/xhand/driver.py`、`scripts/tools/control_xhand.py` | 发现超时保留发现列表；SDK 模块仅在建立连接时使用，断开后释放命令对象。诊断动作序列复用公共 HOME 位置及到位容差校验。 |
| `dexmani_real/sensor/realsense.py` | SDK 回调在首个异常时清空待处理帧、通知读端并保留原错。 |
| `tests/test_robot_commands.py` | 连接四种结果；显式 hold 在写前取消仍须完成保持；CRC 退避期间撤权不重写。复用既有 HOME 输出限制、未知交付、触觉重连和次级诊断测试。 |
| `tests/test_motion_control.py` | 真实 mapper、FK/IK、Keyboard/Camera Jog 至邮箱、Ruckig 运动中反向换目标及制动保持；即使端点合法，参考制动极值越界也会拒绝。 |
| `tests/test_xarm_stop.py` | 实际 Pipe 中消费 PREPARE / HOME 的迟到回复，再完成下一次 PREPARE；真实组合模型拒绝起点自碰撞，以及两端无碰撞、中途 link7 与静态盒相交，臂 HOME 未提交且最终停稳；正常 HOME 走真实驻留判定及反馈间断反例。 |
| `tests/test_policy_rollout.py`、`tests/test_runtime.py` | Joint/EEF 经真实 mapper 到邮箱、EEF 拒解不发布；VR 首次拒解、复用旧命令及原截止边界。已有 Raw、Sidecar、Replay 及三种调度入口继续回归。 |
| `README.md`、`docs/phase0-architecture.md` | 入口约束、复现方法、实测结果与待人工验收项目。 |

以下结果均为独立运行。三列所含测试重叠，每个已运行的测试组均为 0 失败、0 跳过。

| 工作树阶段 | 核心组通过 | 排除可选跟踪组通过 | 完整通过 |
|---|---:|---:|---:|
| Phase 1C 原始 HEAD | 176 | 224 | 244 |
| 单独修复 XHand，含 4 项新增发现测试 | 未单列 | 228 | 248 |
| Phase 1D 首轮收官，核心组含 motion_control | 196 | 244 | 264 |
| 上下游复核后 | **200** | **248** | **268** |

在 Linux x86-64 的 `real_robot` 环境复验。Python 3.10.20、NumPy 1.26.4、Ruckig 0.17.3、Pinocchio 2.7.0、pytest 9.1.1。运行前切换至仓库根目录。

```bash
conda activate real_robot
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests/test_{cli_shutdown,runtime,trial_intent,policy_startup,policy_rollout,robot_commands,xarm_stop,motion_control}.py
python -m pytest -q --ignore=tests/test_pose_tracking.py
python -m pytest -q
ruff check dexmani_real scripts tests
mypy --explicit-package-bases --ignore-missing-imports --check-untyped-defs dexmani_real scripts tests/test_motion_control.py
python -m pip wheel --no-index --no-deps --no-build-isolation . --wheel-dir "$(mktemp -d)"
```

- Ruff 0.16.8 在起点报告四项 BLE001。收尾时按仓库惯例逐行注明捕获理由和规则例外（XHand 断开清理三处、RealSense SDK 回调一处），再次运行上列 Ruff 命令通过。SDK 替身回归覆盖 INIT、关闭与等待相继失败后的中断传播、句柄重试释放及相机回调首错转交。mypy 2.3.0 检查生产代码和脚本共 94 个文件通过，加入新增算法测试文件后 95 个通过；缺少第三方类型的导入按上列参数处理。
- 离线 wheel 构建成功，在独立临时目录从当前源码打包，包内 82 个 Python 模块及标定 JSON 的路径和内容与工作树一致。机器人模型和网格测试从仓库 `assets/` 读取。wheel 构建结果只证明本包可打包；算法复现使用仓库工作树。
- 已在默认配置下逐个运行 `scripts/{collect_teleop,keyboard_teleop,calibrate_camera,run_policy,replay_episode}.py` 和 `scripts/tools/control_xhand.py` 的 `--help`，并运行 collect_teleop、run_policy、control_xhand 的 `--print-config`。九次均正常退出。CLI 核查到参数解析和配置输出为止。
- 本次验证使用已配置环境。普通组需要控制、几何及数据依赖，包含 Pinocchio/hpp-fcl 和 fpsample；本机 fpsample 0.3.3 的安装来源是本地 CPython 3.10 wheel。完整组另使用本地可编辑 CordViP、Torch 和 Cutie 等感知依赖。未验证从空白 Linux CPU 环境可靠安装整组依赖，未添加或运行远程 CI。

### 后续人工真机验收

每项另行取得授权。在受控实验区域由有权限的操作者执行，先确认独立硬件急停可用，核对型号、固件、工具、负载、手型、静态障碍和控制器保护的实际设置。记录代码版本、有效配置、负载、模式、采样时钟、试次数、缺失样本与丢包。按经批准的实验姿态和运动范围，先设备反馈与单设备测量，再联动。遇到意外运动、控制器错误、反馈失去可信度或操作员要求停止，立即终止该项；软件无法确认停止时按现场硬件急停程序处置。

| 项目、目的及前置 | 记录与计算 | 判据、停止条件与证据限制 |
|---|---|---|
| Arm SDK；已准备的 xArm、有界参考，测提交耗时 | 用可选时序记录 `goal_published_ns / scheduled_ns / sdk_started_ns / sdk_finished_ns`、成功标志、SDK/控制器错误；分别计算邮箱等待和 SDK 往返的中位数、P95、最大值。 | 人工预定可接受尾延迟；SDK 错误或期限失效即停。已有替身检验调用顺序、过期拒写；主机计时只能界定调用区间。 |
| Servo；同一臂、预先记录有效 `servo_hz` 与主机负载，测实际节拍 | 相邻 SDK 发起时间差、相对 scheduled 的迟到、调用耗时、丢槽与 trace dropped；若要判断控制器执行周期，需控制器侧采样或独立同步仪器。 | 对照运行配置的周期及 HOME 每点 0.8 周期超期判定；普通流式抖动阈值由人工事先确定。连续异常超期或覆盖不足停止本项。离线 Ruckig 只验证参考。 |
| Tracking；有代表性的经批准臂轨迹、匹配的负载和时钟 | 保存实际发出的逐轴参考、发布标识、反馈查询起止、qpos/qvel；按时间配对，列各轴峰值和 RMS、有效配对率及时间误差。 | 跟踪误差上限需人工确定；误差越限或失去反馈即停。模型和 SDK 回执无法给出实际跟踪精度。 |
| Stop；可独立停止的受控运动、臂反馈与现场观察 | 同步记录请求、`set_state(4)` 发起/返回、最后一次伺服、查询完成、`stop_observed_ns` 和 q/v。必要时用外部观测校准机械停止时刻。 | 按有效配置复核位置漂移和速度，默认 0.002618 rad、0.03 rad/s，连续驻留 0.30 s。可接受物理停止时间另行确定。无法确认停稳立即终止；日志无独立请求/回执时需同步记录，不能从租约反推。 |
| XHand；已确认接线、无接触初态，记录负载和输出上限 | 记录动作/hold 请求、write 次数、CRC、返回码/时间、来源时间、逐指 qpos、告警及 HOME 输出；分别量化回执和实测收敛，观察保持后漂移。 | HOME 取有效位置容差（默认 5°）及驻留判据，普通 hold 实际保持误差需人工确定。持续过流、未知交付未能刷新或保持失败即停。离线仅验证提交和模拟收敛。 |
| Teleop；校准 VR、输入连接稳定、具备同步的采集端时间（如可用） | 记录腕/landmarks 接收、连接代次、tick、obs、IK 结束、邮箱、SDK、首个匹配反馈，列分段延迟和陈旧帧数量。 | 用有效输入年龄预算与目标截止验收拒绝行为，端到端体验阈值人工确定。输入掉线、目标超期或方向不符即停。无同步源时只报告主机接收后的延迟。 |
| Policy；经授权模型、固定输入字段和模式，分别复核 Sync/Async/RTC | 记录请求槽、模型开始/结束、预测截止、交接槽、选中行、已提交 cursor、邮箱/手回复以及 Episode 失败事件。统计推理和交接延迟、过期数。 | 原截止之后的动作不得新提交，失败不推进参考；延迟和容许过期比例人工确定。出现过期写入或进度与提交不符即停。替身仅验证调度，不预测实机模型性能。 |
| Feedback；启用的各设备及对应读端，确认时钟域 | 保存 VR 接收、相机帧号与到达、臂手查询起止、逐指触觉来源、派生帧的源序号、control/obs 时间。统计年龄、重复、间断与不同源的偏差。 | 使用当次有效各源 max_age 和严格截止；陈旧数据获准、时间倒退或关联错误即停。缺少硬件同步时间戳时，只能报告主机观测年龄。 |

现有 Teleop/Keyboard/Replay 时序输出可用于匹配臂伺服和反馈；检查环缓冲覆盖窗口与 dropped。对未持久化的 SDK、策略或停止事件，在获准的人工试验中使用同步外部或控制器日志，缺字段的指标标为未测。[现有时序字段与汇总](../dexmani_real/runtime/teleop_timing.py)

**阶段结论。** 在已审查的软件边界内，Robot 控制接口可作为后续实验生命周期工作的基础。复核未发现需要再次重构控制架构的阻塞项。实时调度、控制器实际保护、现场几何、跟踪与机械停止性能须经上述独立验收。Phase 1 在此收官。

## Phase 2 试次生命周期

基线为 `350574327bc5a219263be34416b61fff9f24ce3c`，实施前工作树干净。原先 TeleopLoop 与 Rollout 各自冻结 D、轮询 writer、保存完成结果和释放句柄。现在两条路径均由 SessionState 接纳试次并在最终运动准入时检查取消代次和停止信号。设备停稳后，TrialRecording 负责轮询操作员、服务反馈与调用 EpisodeRecorder.finish。最终退出时先经过 close_runtime 关闭 Robot、Keyboard 和 SensorWorkers，再完成剩余录制及模型或音频收尾。

EpisodeRecorder 固定首次处置请求、CRC 和原截止时间，负责 Sidecar 和 Raw 文件。TrialRecording 保留尚须收尾的句柄和返回的完成结果。TeleopLoop 根据结果播放音频，Rollout 固定控制时长和停止详情，PolicySession 等 PolicyWorker 回收在途任务后才重新开放 B。

设备替身复现了两个基线缺陷。已接纳试次的 Rollout 构造失败后，D 登记仍开放。已收到操作员停止后若物理停稳确认失败，会话失败但试次原因仍为 `operator`。现在构造异常直接冻结意图，停稳失败保留原始停止详情与控制时长并将试次标为失败。传播到会话的同一个试次异常只在试次结果中登记。另有故障组合回归验证控制错误、HOI 解除请求错误和停稳错误能同时追溯。Teleop 的退出清理错误反映在会话退出码和日志中，Raw 保留原试次结束原因。

在现有 Conda `real_robot` 环境关闭 pytest 插件自动加载后实测。各行是独立运行，测试范围有重叠。

| 工作树与命令范围 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| 基线完整组 | 268 | 0 | 0 |
| A，recorder、runtime、trial_intent、policy_rollout | 108 | 0 | 0 |
| B，runtime、trial_intent、policy_startup、policy_rollout、motion_control、robot_commands、xarm_stop | 199 | 0 | 0 |
| C，cli_shutdown、runtime、recorder、policy_startup、policy_rollout | 136 | 0 | 0 |
| Phase 2 首轮，排除 test_pose_tracking.py | 257 | 0 | 0 |
| Phase 2 首轮，含可选跟踪后端 | 277 | 0 | 0 |
| 上下游复核后，排除 test_pose_tracking.py | 260 | 0 | 0 |
| 上下游复核后，含可选跟踪后端 | 280 | 0 | 0 |

最终 Ruff 通过，mypy 按 `--explicit-package-bases --ignore-missing-imports --check-untyped-defs dexmani_real scripts` 检查 94 个文件通过。collect_teleop 与 run_policy 各自的 `--help` 和 `--print-config` 均返回 0。另在独立临时目录构建离线 wheel，核对其中 82 个 Python 模块及标定文件与当前工作树的内容，解包后成功导入两个应用入口。物理运动及实际停稳效果仍属前述真机验收范围。


上下游复核新增 6 个回归用例，合并了 3 个仅更换应用夹具、实际执行相同共享录制方法的重复用例。调用方已捕获的异常曾导致控制 tick 误置停止、漏记 Raw 行或试次停稳失败未向上传播。现在只处理本次控制或停稳操作产生的异常。达到策略试次数上限后直接进入设备优先的会话关闭。Raw writer 和 reader 共用最终结束原因检查，空原因或尚未完成的标记会保留在暂存目录并报告失败。

## Phase 3 动作调度

在干净的 `e8bec52` 工作树上复测了完整基线。用现有 Teleop 会话夹具和 EpisodeRecorder 复现双击 Q 后最终健康检查抛错：退出码为 1，Raw 仍以 `quit` 发布一行，音频调用依次为 `quit → emergency → save`。另两个反例分别观察到 Esc 提示重复，以及已记录的 loop 错误未阻止成功提示。修复后，异常会话仅发出一次 emergency，正常保存和丢弃继续使用原提示。测试同时核对退出码、最终 WAV、文件处置和四项资源关闭。判断依据是播放调用时已知的错误，后台实际发声由既有播放器负责。

此前 Rollout 在控制 tick 内推进槽位，调用模型，接续预测并更新游标。现在 Rollout 将准入时刻、槽位采样时间和模型结果交给 ActionScheduler，取得本槽请求及选中动作。PolicyWorker 接纳请求后才登记待接续预测；Robot 完整返回后才允许登记已提交进度。Rollout 继续负责授权、映射、设备提交、试次结束和 Raw。迟到 Future 仍经 worker 回收并传播原始异常。此次业务行为修正限于 Teleop 音频；调度提取沿用原始窗口和接续规则。[动作序列接续](policy_deployment.md#动作序列接续)

在旧 Rollout 与新 Scheduler 上对照相同的槽序列 `0,1,2,4,5,6`，取 P=6、A=3、d=2，预测在下次调用前就绪。第 n 批第 i 行编码为 100n+i。请求和截止均以从准入时刻算起的槽号表示。

| 模式 | 请求槽 → 截止槽 | 按槽提交的动作 |
|---|---|---|
| Sync | 0→7，5→12 | 等待，100，101，102，等待，200 |
| Async | 0→6，2→8，5→11 | 等待，101，102，202，203，204 |
| RTC | 0→7，2→8，6→12 | 等待，100，101，102，202，203 |

在现有 real_robot 环境设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，下列独立运行均为 0 失败、0 跳过。

| 验证范围 | 通过 |
|---|---:|
| 修改前完整基线 | 280 |
| 修复后 Teleop 定向组 | 14 |
| Scheduler、rollout、startup、runtime、recorder、trial intent、Robot commands、xArm stop | 242 |
| 完整回归排除可选 pose tracking | 275 |
| 完整回归含可选 pose tracking | 295 |

集成验证覆盖三模式真实邮箱在截止前 1 ns、恰好截止和截止后 1 ns 的接纳结果，Arm Owner 活跃目标到期与替换，以及部分提交的 Raw 和 Sidecar。映射中到期、完整提交后达到时长上限、HOI 重复暂停时旧任务回收与重建历史分别通过定向用例验证。

Ruff 全部通过。mypy 启用未标注函数体检查，95 个源文件通过。collect_teleop 与 run_policy 的 `--help`、`--print-config` 均返回 0。在独立临时目录以 `pip wheel --no-index --no-deps --no-build-isolation` 构建成功，逐字节核对 wheel 内新增的 scheduler.py。已查阅本机配套 PolicyRuntime 对预测形状和有限值的校验。本阶段使用可控模型响应和设备 I/O 替身，未测量现场推理延迟、物理运动和实际播放效果。

### Phase 3 调用链复核

调度器直接使用已推进的槽号，向 Rollout 返回选中动作及其绝对截止。提交游标随所属批次释放。RTC 集成测试从首个请求开始，经过映射和完整提交触发预取与接续。迟到模型错误覆盖试次已停止和请求恰好到期两个回收路径。Teleop 的启动异常、Esc 和最终收尾共用音频对象的一次性 emergency 提示。

复核发现准入接口以 `None` 表示未开始，试次时长判断却也把 `0 ns` 视为未开始。受控时钟从零启动、推进至 250 ms 预算边界的反例在修复前继续运行，修复后得到 `duration_complete` 和 `duration_s=0.25`。试次与控制槽共用同一准入时刻。

复核后定向组 246 项、排除可选跟踪组 279 项、完整组 299 项通过，各组均为 0 失败、0 跳过。Ruff 通过，mypy 检查 95 个源文件通过。两个入口的四项 CLI 检查通过，离线 wheel 构建及解包后的 Scheduler、Rollout、Teleop 导入通过。验证使用现有 real_robot 环境与无硬件路径。

## Phase 6 最终验收

### 机器人控制契约

每个会话创建一个 `MotionAuthority`，供键盘、Robot 和 ArmProcess 共享。父进程用同一把锁协调取消代次和准备时清除普通停止。急停先独立锁存。普通停止已置位时仍可为当前代次做准备。恢复前等待上次 SDK 停止并清空邮箱，生命周期请求被普通取消后还须消费其回复。VR 采集与策略会话另由 `SessionState` 管理试次丢弃意图。键盘点动、相机交互标定和 Replay 直接使用运动授权。

| Robot 入口 | 输入、结果与设备副作用 | 停止期间及失败语义 |
| --- | --- | --- |
| `connect()` | 启动臂 owner，连接启用的手，取得首次有效反馈 | 停止或启动代次失效时中断；入口的 finally 负责关闭部分连接。 |
| `check_health()`、`check_motion_allowed()` | 前者轮询臂 owner 及入口提供的外部服务；后者另查普通停止与急停 | 健康检查可在停止时调用。运动检查先传播故障，再报告取消。 |
| `operation_cancelled(epoch, poll_operator)` | 检查设备和服务健康，按需轮询操作员，返回本代操作是否已取消 | 允许在普通停止期间轮询；设备或服务故障直接传播。 |
| `prepare_streaming(epoch)` | 等待 owner 准备伺服并确认停稳，可轮询操作员输入 | 当前代次可从普通停止开始；旧代次、退出或急停拒绝恢复。 |
| `send_action(command, expires_ns, on_failure=…)` | 全部目标先校验，再发布请求的臂邮箱目标、提交请求的手目标、复查健康。成功返回臂发布时间，纯手命令返回 `None` | 流式提交要求运动准入。失败传播原异常；回调收到本次分设备事实。仅完整提交可推进控制参考或形成完整 Raw 动作。 |
| `read_state()`、`service_feedback()`、`read_hand()` | 分别取臂手快照、按期刷新手反馈、主动读手。缓存保留来源时间与逐指触觉时间 | 停止期间可读。反馈服务传播设备或外部服务故障并置位普通停止。缓存的使用方检查来源时效。 |
| `send_hand_home(qpos, deadline_ns, check_abort)` | 检查操作限位及反馈，以 HOME 输出上限写手并返回过流告警 | HOME 在初始停臂后有独立准入，使用原 HOME 期限和传入的取消检查。 |
| `hold_hand(check_abort=…)` | 用新鲜实测位置和待确认的输出上限提交保持，返回是否及时确认 | 停止期间可用；缺少有效姿态可返回 False。SDK 或截止失败传播异常。 |
| `calibrate_tactile(no_contact=…, cancel_epoch=…, poll_operator=…)` | 在无接触确认及停稳后调用手部校准，返回驱动结果，随后清触觉缓存 | 校准条件或残差不合格返回 False。取消、停稳失败及设备错误传播至调用方。 |
| `stop(hold_hand=…, service=…)`、`service_idle()` | stop 置位后按需保持手，再等待臂停稳。空闲服务处理未完成的停止并刷新反馈 | 可在停止期间重复调用；臂停稳未确认、应做的手保持未确认均报告失败。 |
| `close()` | 置位停止，确认臂停稳，按需保持手，回收臂 owner 和管道，最后断开手 | 只复用本停止周期内仍新鲜的停稳结果。无法取得有效确认时继续清理并报告失败；释放失败的句柄可重试。 |

臂目标从邮箱进入 owner 的 Ruckig 轨迹和 Servo 循环。取邮箱锁后检查绝对单调时钟期限，owner 在轨迹计算与 SDK 写入边界检查目标期限、停止和反馈时效。停止请求经 SDK 处理后，还须用连续新鲜反馈检查速度、位置漂移与驻留时间。组合 HOME 另做初始停稳、手部低输出回位和过流检查、臂路径碰撞检查、实测到位与最终停止。[HOME 实现](../dexmani_real/robot/home.py)

手部首次提交与 CRC 重试使用同一绝对期限，并受用于提交的反馈有效期限制。主线程在每次 SDK 调用边界登记写入，保存返回码和返回时间，只有按时完成回执处理才确认。写前拒绝保留已有保持和刷新义务；写入后交付未知则须刷新反馈，并按该写入的输出上限保持。独立 XHand 诊断也从实际写入尝试开始承担保持义务。手部保持成功只确认一次位置写入回执。释放手部连接后清空反馈缓存，下一次连接从新设备首帧开始积累逐指触觉。最近一次普通命令及其序号由 Robot 持有，录制方通过失败回调保存 Sidecar。[提交失败记录](data.md#提交失败记录)

显式 `hold_hand()` 一经请求就承担保持义务。即使在首次写前取消，下次 stop 仍会尝试保持。PREPARE、Arm HOME 与停止的实测驻留都要求连续有效的关节反馈；从前一查询起点到本次查询完成达到反馈时效上限即中止确认。

Joint 策略裁剪臂目标并拒绝越界手目标；EEF 策略和 VR 限制基座系末端位置并由局部 IK 验收；Replay 逐行拒绝越界的原始绝对目标。普通流式臂控制约束关节参考轨迹，没有在线几何避碰。HOME 对组合模型沿规划曲线采样，交互标定只检查固定 HOME 手型下的候选点。控制器碰撞灵敏度为 `None` 时保留现场设置，显式 `0` 关闭对应检测。SDK 回执、参考轨迹与机械跟踪需分别记录。[各入口约束、证据及真机验收表](#phase-1d-控制契约与验收)

### 修改及其行为证据

2026-11-29 在干净的 `6acf67fd408e458fa4cd8f8b3a5526f3d189dfed` 上独立复跑基线。以下结果对应该 revision 加本阶段工作树差异。主项目共 82 个 Python 模块，scripts 下有 15 个 Python 入口。

| 原职责 | 本次修改 | 保留或修正的行为 |
|---|---|---|
| Teleop 启动观测同时返回采样行和就绪状态 | 三个调用点只消费是否就绪，改为布尔等待；移除未使用的相机快照构造参数，相机首帧就绪后由启动流程赋值 | 启动、writer 阻塞结束、伺服准备后仍各自检查来源时效、取消及期限 |
| 导出时整列读出臂和手目标再拼接 | HDF5 直接读入一份 float64 矩阵的前 7 列和后 12 列 | 实文件逐值比对 SDK 列序、段首实测回填和段内保持；混合有限值与 NaN 仍报首个非法行。10 万行、19 列 float64 的独立读取实验中，tracemalloc 峰值由 30,408,048 降至 15,214,916 字节。测量范围仅含读取和拼接 |
| VR 在 finally 中登记重定向和 IK 时序 | 独立复现两个求解分支同时遭遇诊断异常时丢失首错。现在用已有诊断保护保留原始求解异常，诊断中断锁存急停 | 新回归覆盖两处计算分别遇到 OSError 或 KeyboardInterrupt，核对异常对象、停止信号、急停、Raw 无追加、提交及 IK 游标无推进。仅诊断失败且求解正常时沿用原传播行为 |

动态入口按实际调用方核对。VR 的运动学适配方法由 DexPilot 使用，键盘监听的平台覆写由 pynput 调用，臂与传感器入口由 spawn 调用。Raw writer 的完成事件跨线程，进程退出码与停止确认分属不同事实。时序 ring 的两次序号检查保护复制期间的并发覆写；FK 前的有限值和最终特征有限值保护不同计算边界。这些代码继续承担原职责。

### 最终数据链路与所有权

| 所有者 | 负责的事实及交接点 |
|---|---|
| MotionAuthority / SessionState | 前者持有取消代次、停止、退出和急停；后者在锁内接纳试次、开放和冻结 D 意图 |
| TeleopLoop / VRController | 前者组织输入、试次和上一完整命令的期限；后者从腕姿映射、重定向和 IK 生成候选，完整提交后更新参考 |
| PolicySession / Rollout | Session 组织资源及多段结果，Rollout 拥有本段观测历史、IK 参考、HOI 暂停恢复和终止详情 |
| PolicyWorker / ActionScheduler | Worker 拥有模型和 Future；Scheduler 拥有预测窗口、控制槽与完整提交进度。Rollout 映射所选行，带截止时间交给 Robot |
| Robot / CommandSubmission | 主线程独占手 I/O 并记录逐设备提交事实。臂 owner 独占臂 SDK，从邮箱取目标，经 Ruckig 产生伺服参考，再发布实测反馈 |
| SensorWorkers / TrialRecording / EpisodeRecorder | SensorWorkers 回收感知进程；TrialRecording 协调冻结处置和收尾；EpisodeRecorder 持有 writer、首次处置预算、Sidecar 和目录发布 |

Raw 分开保存观测、来源时间与完整提交目标。离线导出按连续段保持训练动作，与部署共用实测关节特征和几何计算。训练读取 Canonical Zarr，部署按 checkpoint 的观测字段启用设备和预处理。Replay 从所选 Raw 段读取逐行原始目标。[常规与 HOI 实验流程](../README.md#实验流程)

### 软件验收

各行均为独立运行。除显式 deselect 外，按路径排除或单节点选择的其他测试未进入收集。

| 范围 | 基线通过 | 最终通过 | 最终失败 | 最终跳过 | 最终未选中 |
|---|---:|---:|---:|---:|---:|
| 基础组 | 312 | 317 | 0 | 0 | 1 |
| 跨仓库 CPU 对照 | 1 | 1 | 0 | 0 | 0 |
| 可选感知后端 | 20 | 20 | 0 | 0 | 0 |
| 完整回归 | 333 | **338** | 0 | 0 | 0 |
| 导入隔离下的基础组 | — | 317 | 0 | 0 | 1 |

使用现有 real_robot，设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。隔离组通过子进程也加载的临时 sitecustomize 屏蔽 Torch、dexmani_policy、CordViP、Cutie、SAM2、FoundationPose estimater、nvdiffrast 和 Hunyuan 入口，并以新 Python 子进程的 Torch 导入失败核对隔离。保留全部基线断言和容差。

- 新的腕姿→Raw 用例执行真实 VR 锚点映射、IK、Robot、邮箱和 Raw 文件发布，逐值比对 Raw 臂目标与邮箱、手目标与送往 SDK 的关节值，另对照实测臂列。输入、手重定向输出和设备 I/O 使用替身。另在真实库环境用仓库模型成功构造 HandRetargeter 和 DexPilot。
- 历史示教 `pnp_apple_banana/episode_20261120_193502` 经 README 的 RGB 导出路径得到 1 个连续段、313 行、0 拒绝。policy 环境用实际 DP 配方及 build_dataset 读取此 Zarr，得到 306 个训练窗口、0.0625 s 周期、19 维关节、3 通道 RGB，首样本动作形状为 (16,19)。跨仓库测试另对照同文件的训练输入与部署预处理。此次未训练模型。
- 现有 startup、scheduler、rollout 和 robot_commands 测试覆盖 checkpoint 字段准入、三模式预测截止、邮箱竞争及部分提交。data_export 验证 Replay 原目标和缺失拒绝；feature_roundtrip、hoi_protocol 与 pose_tracking 覆盖标注、复用、来源、保持及恢复。trial_intent、recorder、runtime 和 cli_shutdown 覆盖丢弃、失败、超时和真实子进程退出。模型推理与设备 I/O 使用替身。
- `ruff check dexmani_real scripts tests` 通过。按指定参数运行 mypy，97 个文件通过。15 个脚本的帮助、采集/策略/VR 朝向标定/XHand 诊断的四个配置打印均返回 0。上述示教及 close_bucket 的历史 Raw 均通过 `visualize_episode.py --info`。屏蔽专项依赖后分别按对应任务模板打开已有 HOI 标注，逐物体有效标记全真的行数为 313/313、360/360；这项检查覆盖文件关联与来源，不量化跟踪精度。
- 在临时源码目录执行离线 wheel 构建，逐字节核对 82 个模块和 3 个标定 JSON，解包后从该包导入 Teleop 与 Policy 会话。另从 /tmp 运行隔离 Python，在既有 editable 安装下读取三个标定 JSON，运行 ArmFK、HandFK、1024 点手云变换和组合模型碰撞查询。配置 HOME 关节的离线查询无拒绝，指尖和手云输出形状分别为 (1,5,3)、(1,1024,3)，全部有限。读取 7 个事件 WAV 和结束 WAV 的帧数据。未执行声音播放、物理回位或现场标定。

#### 上下游复核

手部重定向把每帧候选或拒绝原因直接交给 VRController，移除了求解器上独立维护、在 reset 和每拍清空的拒绝状态。重定向与臂 IK 共用一处计时及异常处置；普通拒解保留具体原因，诊断单独失败仍向控制循环传播。腕姿到 Raw 的回归在同一控制器上先拒解、再成功提交，核对首次无臂手输出、一次 IK、失败计数、邮箱和实际写盘目标。另用 pnp_apple_banana 的已存标定和关键点运行真实 DexPilot，在退化输入后用下一次有效输入得到 12 维有限候选，完整提交前参考未改变。

采集配置打印与实际启动共用任务、标定和输出选项，显式给出不存在的标定路径也可安全打印。导出先经 RawReader 验证两组 HDF5 目标列，再分配结果矩阵。历史样本导出 313 行 joint_state、action 和 action_ee，宽度分别为 19、19、21，零拒绝。checksum 出现在 HDF5 损坏错误的识别路径；本链路没有自行计算文件哈希。

复核后按上表独立复跑，测试数量与结果相同。定向组 runtime、motion_control、data_export、policy_rollout 共 119 项通过。Ruff、mypy、脚本帮助、配置打印和离线 wheel 核对通过；从解包目录导入了 VR 控制器、手部求解器和导出模块。

### 复现环境与源码身份

Linux x86-64，Python 3.10.20，pytest 9.1.1。NumPy 1.26.4、SciPy 1.15.3、h5py 3.16.0、Zarr 2.18.3、PyAV 17.1.0、Pinocchio 2.7.0、Ruckig 0.17.3、dex-retargeting 0.4.6、Torch 2.4.1+cu124、trimesh 4.12.2、Open3D 0.19.0。xArm SDK 1.18.4、xhand_controller 1.5.2；pyrealsense2 解析到环境内的 CPython 扩展，未发现其 Python 发行包版本。

| 源码 | 本次身份与影响 |
|---|---|
| 主项目 / CordViP | 两者均从本工作树 editable 导入，CordViP 0.1.0 位于 third_party/cordvip_geometry；可选组使用当前后端 |
| dexmani_policy | 相邻工作树 editable 0.1.0，008a532948119eab012200545898182a236a2dfc。5 个本地文件涉及 InteractionFlow 模型、配方和文档；用于 CPU 对照的 datasets/demonstration.py、deployment.py 与 HEAD 一致 |
| FoundationPose++ / Cutie | 58aa7154de23ae86d542366858fc6bcca3b747b0，12 个本地修改涉及 Cutie、估计器、细化、评分及 Kalman。验收限于本地补丁组合 |
| Grounded-SAM-2 / Hunyuan3D | 分别为 b7a9c29f196edff0eb54dbe14588d7ae5e3dde28（2 个修改）、82920d643c0dc2f7bfd7255f45f62d386edfe60c（1 个修改）。SAM2 导入本地工作树；未执行 GPU 分割或重建 |
| nvdiffrast | 环境内安装 0.4.0，安装记录指向 third_party/nvdiffrast；当前源树 253ac4fcea7de5f396371124af597e6cc957bfae，干净。安装记录未给出构建时的 commit |
| VR SDK | hand-tracking-sdk 1.1.0，相邻工作树 editable，56483cc3b1283d599d8eaa944cebc88b06e16f33，干净 |

### 人工真机验收与交付边界

以下各项待授权现场操作者执行。先登记设备型号、固件、负载、工作空间、配置、有效标定、模型与任务条件，根据设备规格及研究任务预定阈值。确认硬件保护和独立停止能力后，从静态反馈与空载小范围动作开始；失去反馈、发生未知交付或无法确认停稳时中止并按现场程序处置。[控制实验的信号与计算方法](#后续人工真机验收)

| 实验 | 操作和应留证据 |
|---|---|
| 设备反馈及 SDK | 连接启用的设备，记录首次反馈、来源年龄、错误与 CRC、控制器状态 |
| Arm / Hand | 发送经批准的有限参考，配对参考与实测关节，计算逐轴误差、速度及配对率 |
| 停止与急停 | 在可独立停止的空载条件下分别请求停止和急停；记录请求、SDK 返回、连续 q/v 驻留及独立观察，量化延迟 |
| Teleop | 同步保存腕姿、手部标志点、映射、邮箱与反馈；检查方向、跟随连续性、重定向及跳槽 |
| Raw | 采集一段含动作与停止的真实 RGB-D 示教，检查视频、关节、触觉、来源时间、段边界及提交事件 |
| Policy | 固定 checkpoint 与初态分别运行 Sync / Async / RTC，对照推理完成、槽位、截止、实际目标与会话结局 |
| Replay | 选已检查的连续段，核对原始目标、重发目标及反馈误差，单列末端停稳 |
| HOI | 用已知尺寸物体和有参考的位姿序列进行遮挡试验，核对表面或位姿误差、保持来源、失效与恢复时间 |
| 闭环任务 | 预定义任务成功条件、初态及试次数，逐试次保留结果和中止原因，报告成功数与总数 |

本阶段已解决可复现的 VR 错误覆盖，完成接口与读取路径精简。软件验收无已知未处置阻塞项。正式支持工作树加 editable 安装，环境复现依赖实际使用的本地源码与资产。现有 AGENTS.md 已覆盖状态所有权、设备边界与实验验证。回归依赖本机 Pinocchio、Ruckig、系统库及带补丁的后端，保留已实测的本地命令。当前 Torch 的 CUDA 可用性为假；真实权重推理时延、跟踪和重建质量、SDK 通信、机械停稳、音频效果及科研任务成功率仍待现场验收。外部工作树未修改。

### F01 遥操作初始观测截止

基线 `216c395d` 的 `wait_for_start_observation()` 先判断就绪，再检查截止。受控时钟下，有效观测在截止前 1 ns、恰好截止和截止后 1 ns 均获准。伺服准备后先等待手反馈、再于原截止取得有效观测时，`start_episode()` 也错误返回成功。

修复后在完成反馈与观测检查后、返回成功前检查原绝对截止。三个边界依次返回 `True / False / False`。有效但超时的观测登记 `initial_observation_timeout`；无效观测与关节反馈未就绪保留各自原因。重试到原截止时结束试次，未调用运动准入。该预算用于判断结果能否准入，阻塞中的 SDK 调用仍可越过截止才返回。

三个准备阶段分别在首次观测、录制 writer 启动后、伺服准备后调用同一等待方法。每次调用独立计时，内部重试沿用该次截止。writer 启动后还要求启用的关节来源时间达到 writer 启动完成时刻。测试分别向臂和手提供早 1 ns 的样本，即使仍在反馈有效期内，也要等新样本才能通过。

`real_robot` 无硬件复核使用真实观测读取与校验、设备和 VR 输入替身、受控时钟。9 个 F01 用例在基线上 3 失败、6 通过，修复后全部通过。在临时副本中将截止判定所用的读钟提前到观测校验之前，恰好截止和晚 1 ns 两例再次失败。定向运行 runtime、trial_intent、cli_shutdown 分别通过 69、2、3 项。基础组 326 通过、0 失败、0 跳过、1 未选中，按约定排除 pose_tracking 文件。Ruff 通过，mypy 检查 97 个源文件通过。采集入口的帮助与配置打印、离线 wheel 构建均通过，包内 `teleop/loop.py` 与工作树一致。

## LeRobotDataset 离线对照

此记录来自 2026-11-27 的 `7bb6c4f`，比较 Raw Episode 与 LeRobot 0.7.0 的文件写入和读取行为。

每个 Raw 试次独立发布，可包含多个连续段。采集后可单独更新该试次的 `hoi.h5`。离线对照的 LeRobot 0.7.0 使用默认 Parquet 写入流程，独立读者在 `finalize()` 后可打开数据集，新增 HOI 列会生成新的数据集分片。

与 LeRobotDataset 对照时，实测时间需单独保留，标准 `timestamp` 由帧号与 FPS 生成。要重现点云，应无损保存原始深度计数并使用该相机记录的 `depth_scale`。要精确重现回放目标，可用 `dataset.select_columns(...).with_format("arrow")` 读取原始 `float64` 动作列，默认逐帧张量读取会转为 `float32`。
