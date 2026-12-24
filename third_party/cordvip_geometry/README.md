# cordvip_geometry

给定米制物体网格和一段 RGB-D 序列，`cordvip_geometry` 逐帧估计各个刚体的六自由度位姿。输出 `T_color_from_object` 将物体局部坐标变换到彩色相机坐标系。它是 4 × 4 齐次矩阵，平移单位为米。

跟踪器允许一帧只返回部分物体。[DexMani Real 的在线进程](../../dexmani_real/object_tracking/online.py)只在全部物体都有位姿时发布新的场景点云。[离线标注](../../dexmani_real/object_tracking/annotation.py)负责同段内的短时保持和可选回补。准备任务网格、生成模板、写入 `hoi.h5` 和导出训练集的步骤见[手物跟踪实验](../../docs/hoi.md)。

## 安装与权重

以下命令在 DexMani Real 仓库根目录执行。只读取和采样已有的米制 CAD 时，可运行 `python -m pip install -e 'third_party/cordvip_geometry[mesh]'`。网格超过[面数上限](src/cordvip_geometry/mesh.py)需要简化时，将命令中的 `[mesh]` 换成 `[cloud]`，同时安装 Open3D。

### RGB-D 跟踪

使用已有的 Linux x86-64 Conda 环境。环境中需有 Python 3.10 或更高版本、PyTorch、torchvision、NumPy 和 Transformers，以及 Git、C++ 编译器、Conda 环境下的 `nvcc` 和 CUDA 头文件。实际跟踪需要 CUDA GPU。

```bash
conda activate real_robot
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

[安装脚本](scripts/install_perception.sh)会检出固定版本的后端源码、应用本地补丁、安装本包并编译 nvdiffrast。已有源码的版本不匹配时脚本会退出。默认下载命令将 Grounding DINO、SAM 2.1 Small 和 Cutie 权重放到 `third_party/weights/`。

**FoundationPose 权重需单独准备。** 在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下，按 [`FOUNDATIONPOSE_VERSIONS`](src/cordvip_geometry/weights.py) 列出的版本分别建目录，每个目录应有 `config.yml` 和 `model_best.pth`。

用下面的命令检查默认配置所需的文件是否齐全。检查过程不加载模型，无法验证权重内容或 GPU 推理。

```bash
python - <<'PY'
from pathlib import Path

from cordvip_geometry import TrackingConfig
from cordvip_geometry.tracking import check_tracking_resources

check_tracking_resources(Path.cwd(), TrackingConfig())
print("跟踪资源文件齐全")
PY
```

### 从参考图重建网格

只有从单张参考图重建形状时才需要这一步。先完成跟踪环境安装，再在同一环境中安装 [Hunyuan3D 重建后端](src/cordvip_geometry/reconstruction.py)并下载形状模型。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

## 跟踪一段序列

示例沿用 [`pick` 任务的方块网格](../../docs/hoi.md#准备一份方块任务)。给 `track_block` 传入按采集顺序排列的 [`RGBDFrame`](src/cordvip_geometry/camera.py) 序列。网格表和提示词表应包含相同的物体名称。提示词转成小写、去掉首尾空白和末尾英文句点后仍须互不相同。

```python
from collections.abc import Iterable
from pathlib import Path

from cordvip_geometry import RGBDFrame, SceneTracker, TrackingConfig


def track_block(frames: Iterable[RGBDFrame]):
    root = Path.cwd()
    meshes = {"block": root / "task_assets/pick/block/mesh/mesh_tracking.obj"}
    prompts = {"block": "wooden block"}
    tracker = SceneTracker(meshes, workspace=root, config=TrackingConfig())

    for index, frame in enumerate(frames):
        result = tracker.initialize(frame, prompts) if index == 0 else tracker.track(frame)
        if "block" in result.poses:
            print(frame.source_sequence, result.poses["block"][:3, 3])
        else:
            print(frame.source_sequence, result.failures["block"])
        yield result
```

用 `for result in track_block(frames)` 逐帧消费结果。`initialize` 会清空上一轮的运动状态和掩码记忆，并处理首帧。后续即使暂时没有定位到方块，也应继续调用 `track`。重复初始化会丢掉跟踪历史。

| 输入 | 约定 |
| --- | --- |
| `rgb`、`depth_m` | RGB 为 `(H, W, 3)`，深度为 `(H, W)`。两者使用同一彩色像素网格，深度为彩色相机系的 Z 值，单位为米 |
| `K`、`distortion_model`、`distortion_coeffs` | 3 × 3 彩色内参、畸变模型和五个系数。同一轮内保持相机参数与图像尺寸不变。已校正的图像使用 `distortion.none` 和五个零 |
| `source_sequence`、`timestamp_ns` | 两者均为正数。来源序号严格递增，来源时间以纳秒计，可以相同但不能倒退 |

DexMani Real 的[帧转换函数](../../dexmani_real/object_tracking/task.py)将原生深度投影到彩色网格，再构造 `RGBDFrame`。读取 [`SceneResult`](src/cordvip_geometry/tracking.py) 时，以 `poses` 中是否存在物体名判断当前帧是否有结果。`quality` 保存已有的质量指标，未接受的物体通过 `failures` 给出阶段和原因。

## 判断遮挡与跟踪失效

首次定位时，[Grounding DINO 与 SAM2](src/cordvip_geometry/segmentation.py)提取目标掩码，[FoundationPose++](src/cordvip_geometry/foundationpose.py)按评分顺序提供配准候选。后续帧由 [Cutie](src/cordvip_geometry/cutie.py) 传播掩码，[卡尔曼滤波器](src/cordvip_geometry/kalman.py)结合时间间隔和掩码中心预测运动，随后细化位姿。

跟踪器比较渲染深度、实测深度与前景轮廓。首次配准和恢复配准都要求 `VALID`。连续跟踪还要先检查刚体变换和网格中心，再按下表决定是否接受候选。

| 内部几何判定 | 连续跟踪的行为 |
| --- | --- |
| `VALID` | 接受该位姿，更新运动状态 |
| `OCCLUDED` | 可见证据不足，保留已有状态，本帧不输出这个物体的位姿 |
| `LOST` | 深度或轮廓存在冲突。默认仍接受通过前置检查的候选，严格模式下拒绝 |

这些判定用于跟踪器内部决策。`failures` 中的 `INITIALIZING`、`TRACKING` 和 `REACQUIRE` 表示物体当前所处的阶段。某个物体暂时失效时，其他物体仍可更新。

## 设置对照实验

直接调用 Python 时将 [`TrackingConfig`](src/cordvip_geometry/tracking.py) 传给 `SceneTracker`。使用 DexMani Real 时，把需要改变的字段写进实验 YAML 的 `hoi_tracking` 下。下面的实验只收紧连续跟踪的接受条件。

```yaml
hoi_tracking:
  require_valid_tracking: true
```

| 参数 | 默认值 | 改动的影响 |
| --- | --- | --- |
| `require_valid_tracking` | `false` | 设为 `true` 后，连续跟踪拒绝 `LOST` 候选 |
| `recovery_enabled` | `true` | 几何或中心检查失败，或严格模式拒绝 `LOST` 后，从后续帧尝试重新配准。关闭它不影响尚未定位物体的首次配准重试 |
| `kalman_enabled` | `true` | 关闭后沿用上次姿态和中心深度，按当前掩码位置更新横向初值 |

比较两次跟踪时，固定网格、相机序列和提示词，分别检查单个物体的位姿覆盖和所有物体同时可用的帧数。后者决定在线流程何时能发布新的物体点云。
