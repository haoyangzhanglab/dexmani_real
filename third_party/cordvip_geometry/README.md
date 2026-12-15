# cordvip_geometry

`cordvip_geometry` 用物体网格和 RGB-D 序列估计物体的 6D 位姿。网格可以来自已有 CAD，也可以从单张参考图重建，再按实测尺寸定标。

后端输出从**物体系到彩色相机系**的 4 × 4 变换矩阵 `T_color_from_object`，平移单位为米。DexMani Real 负责采样物体表面、应用相机外参、生成基座系点云。任务目录、示教标注、训练和部署见[手物交互点云指南](../../docs/object_reconstruction.md)。

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体维护独立的跟踪状态。输入 [RGBDFrame](src/cordvip_geometry/camera.py) 包含彩色图、对齐到彩色图的米制深度、相机内参与畸变参数、来源帧号和时间戳。

| 阶段 | 核心模块 | 作用 |
| --- | --- | --- |
| 首帧分割 | [Grounding DINO 与 SAM2.1](src/cordvip_geometry/segmentation.py) | 按英文描述定位并分割目标。每条描述需要唯一匹配一个物体 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 结合米制网格、掩码和 RGB-D 估计物体位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 与 [Kalman 滤波](src/cordvip_geometry/kalman.py) | 传播掩码并预测运动，再由 FoundationPose++ 细化位姿 |

每轮首帧调用 `initialize(frame, prompts)`，后续新帧按采样顺序调用 `track(frame)`。同一轮内保持相机参数不变。首帧未定位的物体会在后续帧重试。位姿异常或物体中心偏离深度观测时，默认尝试重新配准，恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

`SceneResult.poses` 只包含本帧接受的位姿。掩码或有效深度不足时，可能缺少个别物体。`failures` 说明缺失原因，`quality` 提供质量指标。是否沿用上一帧完整场景由 [DexMani Real](../../docs/object_reconstruction.md#标注与导出) 决定。

## 安装

以下命令从 [DexMani Real 仓库根目录](../../README.md#安装与配置)运行。已有米制网格时可先在 CPU 上生成模板。离线标注和在线部署共用 RGB-D 跟踪环境，只有从照片生成网格时才需要单图重建模型。

### 从已有 CAD 生成模板

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

按[任务资产说明](../../docs/object_reconstruction.md#准备任务资产)放置米制网格，运行网格准备与模板采样脚本。这一步无需模型权重。若原网格以毫米为单位，可先转换为米，输出文件为 `mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/mesh_mm.obj \
  --scale-to-meters 0.001 --output /path/to/mesh
```

### RGB-D 跟踪

激活已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境。准备 Git、C++ 编译器以及环境内的 CUDA 编译器和头文件。[安装脚本](scripts/install_perception.sh)获取跟踪源码并编译扩展。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

[下载命令](src/cordvip_geometry/weights.py)将 Grounding DINO、SAM2.1 和 Cutie 的权重保存到 `third_party/weights/`。另按 [FoundationPose++ 安装说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)准备两组位姿模型权重。

在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下放置 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 两个目录，各含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

在上述跟踪环境中安装 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py) 并下载形状模型。重建使用分割和形状模型，跟踪时才需要位姿模型权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

单独处理一张参考图时，下例选择检测置信度最高的候选，按网格 X 轴的实测宽度 8 cm [定标](src/cordvip_geometry/mesh.py)。输出目录包含未定尺度的 `mesh_unscaled.obj` 和米制的 `mesh_m.obj`。

```bash
python -m cordvip_geometry reconstruct --image /path/to/reference.jpg \
  --prompt "red apple" --headless --instance 0 \
  --size-axis x --size-meters 0.08 --output /path/to/mesh
```
