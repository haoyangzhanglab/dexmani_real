# cordvip_geometry

为刚体准备米制网格，从 RGB-D 序列估计每个物体的六自由度位姿。输出 `T_color_from_object` 是从物体系到彩色相机系的 4 × 4 齐次变换，平移单位为米。

在 DexMani Real 中使用时，按[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)准备网格和模板。**本库负责相机系位姿，Real 负责固定模板采样、应用相机外参和生成基座系点云。**

## 位姿估计流程

| 阶段 | 核心模块与职责 |
| --- | --- |
| 准备网格 | [mesh](src/cordvip_geometry/mesh.py) 读入 CAD，或用 [reconstruction](src/cordvip_geometry/reconstruction.py) 从单图重建形状，按实测尺寸定标 |
| 首次定位 | [Grounding DINO 和 SAM2.1](src/cordvip_geometry/segmentation.py) 根据英文描述定位物体并提取掩码。[FoundationPose++](src/cordvip_geometry/foundationpose.py) 将网格与掩码内的 RGB-D 观测配准 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 传播掩码，[Kalman 滤波](src/cordvip_geometry/kalman.py)预测运动，FoundationPose++ 用当前帧细化位姿 |
| 恢复跟踪 | [SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护状态。尚未定位的物体继续尝试初始化，位姿中心与观测深度明显不符时默认在后续帧尝试重新配准。恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack) |

## 单独使用跟踪器

`mesh_paths` 和 `prompts` 以相同的物体名为键，分别提供米制网格路径和能唯一定位该物体的英文描述。`repo_root` 指向包含 `third_party/` 的仓库根目录。

每个 [RGBDFrame](src/cordvip_geometry/camera.py) 提供 RGB、对齐到彩色图的米制深度、相机内参和畸变参数。序列内保持相机参数固定，只传入新帧，来源序号严格递增，时间戳不倒退。

```python
from cordvip_geometry import SceneTracker


def track_sequence(repo_root, mesh_paths, prompts, frames):
    tracker = SceneTracker(mesh_paths, workspace=repo_root)
    for i, frame in enumerate(frames):
        scene = tracker.initialize(frame, prompts) if i == 0 else tracker.track(frame)
        yield frame.source_sequence, scene
```

`scene.poses` 只包含本帧接受的位姿，`scene.failures` 说明其余物体缺失的原因。多物体场景允许部分成功。Real 使用完整场景的规则见[在线部署](../../docs/object_reconstruction.md#在线部署)。

初始配准和恢复只接受 `VALID`。连续跟踪时，`OCCLUDED` 保留旧状态，本帧不输出位姿。默认配置仍可接受通过几何与中心检查的 `LOST` 候选。若实验要求全程只接受 `VALID`，在离线标注和在线部署中统一设置 `RealConfig(hoi_tracking=TrackingConfig(require_valid_tracking=True))`。

## 安装

以下命令从 [DexMani Real 根目录](../../README.md#安装与配置)运行。仅处理 CAD 可用 CPU。离线位姿标注与在线跟踪共用 GPU 后端，只有从照片生成网格时才需额外安装单图重建模型。

### 米制网格

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

已有米制三角网格可直接使用。若 OBJ 的单位是毫米，用下例转换，输出目录中会生成 `mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/apple_mm.obj \
  --scale-to-meters 0.001 --output assets/pointcloud_template/object/pick_apple/apple/mesh
```

### RGB-D 跟踪

使用已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境。需 CUDA GPU、Git、C++ 编译器以及环境内的 CUDA 编译器和头文件。[安装脚本](scripts/install_perception.sh)获取后端并编译扩展，`download` 将 Grounding DINO、SAM2.1 和 Cutie 权重放到 `third_party/weights/`。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

**FoundationPose++ 权重需[另行获取](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)。** 在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下准备 `2023-10-28-18-33-37/` 和 `2024-01-11-20-02-45/`，两个目录都应包含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

在已完成跟踪安装的环境中增加 Hunyuan3D-2.1。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

准备好照片与实测尺寸后，按[任务资产指南](../../docs/object_reconstruction.md#准备任务资产)生成跟踪网格和模板。单独处理一张图片可运行 `python -m cordvip_geometry reconstruct --help` 查看参数。
