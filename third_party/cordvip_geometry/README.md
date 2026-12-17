# cordvip_geometry

`cordvip_geometry` 为 DexMani Real 提供两项能力。实验准备时，它将 CAD 或单张参考图转换为米制物体网格。运行时，它结合网格和 RGB-D 序列，逐帧估计一个或多个物体的六自由度位姿。

**输出是物体系到彩色相机系的变换 `T_color_from_object`**，形状为 4 × 4，平移单位为米。DexMani Real 负责采样固定模板、应用相机外参、生成基座系点云。准备任务、标注示教或部署 CordViP 请看[手物点云指南](../../docs/object_reconstruction.md)。

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体维护跟踪状态。新序列从检测和配准开始，已定位的物体进入连续跟踪。

| 阶段 | 核心模块 | 输入与结果 |
| --- | --- | --- |
| 定位与分割 | [Grounding DINO 和 SAM2.1](src/cordvip_geometry/segmentation.py) | 用英文描述定位目标并提取掩码。每条描述需唯一匹配一个物体 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 结合物体网格、掩码和 RGB-D 估计初始位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) · [Kalman 滤波](src/cordvip_geometry/kalman.py) · FoundationPose++ | 传播掩码、预测运动，再用新帧细化位姿 |

首帧未定位的物体会在后续帧重试。跟踪中若位姿与掩码内的深度中心明显不符，默认尝试重新配准，恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

### 输入与输出

1. 创建 `SceneTracker(mesh_paths, workspace=repo_root)`。`mesh_paths` 将物体名映射到米制网格路径，`repo_root` 指向包含 `third_party/` 的仓库根目录。
2. 每个新相机帧对应一个 [RGBDFrame](src/cordvip_geometry/camera.py)，包含 RGB、对齐到彩色图的米制深度、内参、畸变参数、来源帧号和纳秒时间戳。
3. 用 `initialize(frame, prompts)` 处理首帧，`prompts` 的键与网格清单一致。后续每个新帧调用一次 `track(frame)`。同一序列内帧号严格递增，时间戳不倒退，相机参数保持一致。

两种调用都返回 `SceneResult`。`poses` 仅含本帧接受的位姿，`failures` 记录缺失原因，`quality` 提供质量指标。部分物体丢失时，其余位姿仍可返回。上层的[离线标注](../../dexmani_real/dataprocess/annotation.py)和[在线跟踪](../../dexmani_real/deploy/vision.py)各自决定何时可沿用较早的完整场景。

## 安装

以下命令均从 [DexMani Real 根目录](../../README.md#安装与配置)运行。只处理 CAD 可使用 CPU。离线标注与在线部署共用 RGB-D 跟踪环境，只有从照片生成网格时才需要单图重建模型。

### 米制网格

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

已有米制网格时直接放入[任务目录](../../docs/object_reconstruction.md#准备任务资产)。若 CAD 单位为毫米，用 [scale](src/cordvip_geometry/mesh.py) 转成米，以下示例在输出目录生成 `mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/apple_mm.obj \
  --scale-to-meters 0.001 --output assets/pointcloud_template/object/pick_apple/apple/mesh
```

### RGB-D 跟踪

跟踪需要支持 CUDA 的 GPU。使用已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境，准备 Git、C++ 编译器、环境内的 CUDA 编译器与头文件。[安装脚本](scripts/install_perception.sh)获取后端源码并编译扩展，`download` 将 Grounding DINO、SAM2.1 和 Cutie 权重放入 `third_party/weights/`。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

**FoundationPose++ 的两组权重需[另行获取](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)。** 放入以下目录，每个子目录应包含 `config.yml` 和 `model_best.pth`。

```text
third_party/FoundationPose-plus-plus/FoundationPose/weights/
├── 2023-10-28-18-33-37/
└── 2024-01-11-20-02-45/
```

### 可选单图重建

在上述环境中增加 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py)。分割模型提取前景，形状模型生成网格，再用实测尺寸定标。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

按[任务资产说明](../../docs/object_reconstruction.md#准备任务资产)提供照片、英文描述和尺寸。单独处理一张图可运行 `python -m cordvip_geometry reconstruct --help` 查看参数。
