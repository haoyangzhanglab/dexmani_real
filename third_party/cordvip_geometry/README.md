# cordvip_geometry

这个包负责两件事。实验准备时，将 CAD 或单张参考图转换为米制物体网格。跟踪时，结合网格和 RGB-D 序列，估计每个物体相对彩色相机的六自由度位姿。

**输出为 `T_color_from_object`**，即物体系到彩色相机系的 4 × 4 齐次变换，平移单位为米。[DexMani Real](../../docs/object_reconstruction.md) 负责采样固定模板、应用相机外参、生成基座系点云。准备任务目录和标注示教请从[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)开始。

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 按物体维护跟踪状态。新序列从检测和配准开始，已定位的物体进入连续跟踪。

| 阶段 | 核心模块 | 作用 |
| --- | --- | --- |
| 定位与分割 | [Grounding DINO 和 SAM2.1](src/cordvip_geometry/segmentation.py) | 用英文描述定位目标，提取物体掩码。每条描述需唯一匹配一个物体 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 结合米制网格、掩码和 RGB-D 求初始位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py)、[Kalman 滤波](src/cordvip_geometry/kalman.py) 和 FoundationPose++ | 传播掩码、预测运动，再用当前帧细化位姿 |

首帧未定位的物体会在后续帧重试。跟踪中若物体中心与掩码内的深度明显不符，默认尝试重新配准。恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack)。

### 输入与输出

`mesh_paths` 和 `prompts` 使用相同的物体名作为键，分别提供米制网格路径和英文描述。`repo_root` 指向包含 `third_party/` 的仓库根目录。每段新序列用 `initialize` 处理首帧，随后每个新相机帧调用一次 `track`。

```python
from cordvip_geometry import SceneTracker

tracker = SceneTracker(mesh_paths, workspace=repo_root)
for i, frame in enumerate(frames):
    scene = tracker.initialize(frame, prompts) if i == 0 else tracker.track(frame)
    for name, pose in scene.poses.items():
        print(name, pose[:3, 3])
```

`frames` 中的每个 [RGBDFrame](src/cordvip_geometry/camera.py) 包含 RGB、对齐到彩色图的米制深度、内参、畸变参数、来源帧号和纳秒时间戳。同一序列内帧号严格递增，时间戳不倒退，相机参数保持一致。

`SceneResult.poses` 只含本帧接受的位姿。部分物体丢失时，其他物体仍可返回结果，缺失原因见 `failures`。是否沿用较早的完整场景由[离线标注](../../dexmani_real/dataprocess/annotation.py)和[在线部署](../../dexmani_real/deploy/vision.py)分别决定。

## 安装

以下命令从 [DexMani Real 根目录](../../README.md#安装与配置)运行。只处理已有 CAD 时可用 CPU。离线标注和在线部署共用 RGB-D 跟踪环境，从照片生成网格再增加单图重建依赖。

### 米制网格

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

已有米制三角网格时，将它放到物体目录的 `mesh/mesh_m.obj`。若 CAD 单位为毫米，下面的命令将其转换为米，输出文件为 `mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/apple_mm.obj \
  --scale-to-meters 0.001 --output assets/pointcloud_template/object/pick_apple/apple/mesh
```

### RGB-D 跟踪

准备支持 CUDA 的 GPU 和已安装 PyTorch、torchvision、NumPy、Transformers 的 Conda 环境。需要 Git、C++ 编译器及环境内的 CUDA 编译器和头文件。[安装脚本](scripts/install_perception.sh)获取后端源码并编译扩展，`download` 将 Grounding DINO、SAM2.1 和 Cutie 权重放入 `third_party/weights/`。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

**FoundationPose++ 的两组权重需[另行获取](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)。** 放在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下的 `2023-10-28-18-33-37/` 和 `2024-01-11-20-02-45/` 目录，每个目录都应包含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

在已完成跟踪安装的环境中增加 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py)。分割模型提取前景，形状模型生成网格，再按实测尺寸定标。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

安装后按[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)提供参考图、英文描述和尺寸。单独处理一张图时可用 `python -m cordvip_geometry reconstruct --help` 查看参数。
