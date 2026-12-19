# cordvip_geometry

从 CAD 或单张参考图准备米制物体网格，再结合 RGB-D 序列跟踪每个物体的六自由度位姿。包的主要输出是 **`T_color_from_object`**，即物体系到彩色相机系的 4 × 4 齐次变换，平移单位为米。

[DexMani Real](../../docs/object_reconstruction.md) 负责采样固定模板、应用相机外参，并生成基座系物体点云。准备 CordViP 数据集时，按[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)组织文件。

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护状态。同一帧里，已定位的物体可以继续跟踪，尚未定位的物体可以重新尝试初始化。

| 阶段 | 核心模块 | 处理过程 |
| --- | --- | --- |
| 定位与分割 | [Grounding DINO 和 SAM2.1](src/cordvip_geometry/segmentation.py) | 用英文描述定位物体并提取掩码 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 将米制网格与掩码内的 RGB-D 观测对齐，估计初始位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py)、[Kalman 滤波](src/cordvip_geometry/kalman.py) 和 FoundationPose++ | 传播掩码、预测运动，再用当前帧细化位姿 |
| 跟踪恢复 | [SceneTracker](src/cordvip_geometry/tracking.py) | 物体中心与观测深度明显不符时，默认在后续帧尝试重新配准，恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack) |

### 输入与输出

`mesh_paths` 和 `prompts` 使用相同的物体名作为键，分别提供米制网格路径和英文描述。每条描述应能唯一定位一个物体。`repo_root` 指向包含 `third_party/` 的仓库根目录。

每个 [RGBDFrame](src/cordvip_geometry/camera.py) 包含 RGB、对齐到彩色图的米制深度、内参和畸变参数。每段新序列调用一次 `initialize`，随后只对新帧调用 `track`。同一序列内相机参数保持不变，来源帧号严格递增，时间戳不倒退。

```python
from cordvip_geometry import SceneTracker


def track_sequence(repo_root, mesh_paths, prompts, frames):
    tracker = SceneTracker(mesh_paths, workspace=repo_root)
    for i, frame in enumerate(frames):
        scene = tracker.initialize(frame, prompts) if i == 0 else tracker.track(frame)
        yield frame.source_sequence, scene
```

`scene.poses` 只包含本帧接受的位姿，`scene.failures` 给出缺失原因。调用方可据此判断场景是否完整。沿用历史场景或回补缺口的规则见[离线标注与在线部署](../../docs/object_reconstruction.md#在线部署)。

## 安装

从 [DexMani Real 根目录](../../README.md#安装与配置)运行以下命令。只准备已有 CAD 时可用 CPU。离线标注和在线部署共用 RGB-D 跟踪环境。只有从照片生成网格时才需要单图重建。

### 米制网格

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

已有米制三角网格时，直接放到物体目录的 `mesh/mesh_m.obj`。若原始 OBJ 以毫米为单位，以下命令将其转换为米并生成 `mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/apple_mm.obj \
  --scale-to-meters 0.001 --output assets/pointcloud_template/object/pick_apple/apple/mesh
```

### RGB-D 跟踪

在已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境中运行。需要支持 CUDA 的 GPU、Git、C++ 编译器，以及环境内的 CUDA 编译器和头文件。[安装脚本](scripts/install_perception.sh)获取跟踪后端并编译扩展，`download` 将 Grounding DINO、SAM2.1 和 Cutie 权重放入 `third_party/weights/`。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

**FoundationPose++ 权重需[另行获取](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)。** 在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下准备 `2023-10-28-18-33-37/` 和 `2024-01-11-20-02-45/` 两个目录，每个目录都应包含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

在已完成跟踪安装的环境中增加 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py)。程序先分割前景、生成网格，再用实测尺寸定标。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

准备好参考图和尺寸后，返回[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)生成跟踪网格和模板。单独处理一张图时可用 `python -m cordvip_geometry reconstruct --help` 查看参数。
