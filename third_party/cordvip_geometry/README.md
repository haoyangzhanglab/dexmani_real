# cordvip_geometry

`cordvip_geometry` 根据米制网格和 RGB-D 序列跟踪物体的 6D 位姿。已有 CAD 可以直接使用，只有照片时可先重建网格并按实测尺寸定标。

后端输出从**物体系到彩色相机系**的 4 × 4 变换矩阵 `T_color_from_object`，平移单位为米。DexMani Real 负责采样物体表面、应用相机外参并生成基座系点云。任务目录、离线标注和在线部署见[手物交互点云指南](../../docs/object_reconstruction.md#实验流程)。

## 位姿估计流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个任务物体维护独立的跟踪状态。输入 [RGBDFrame](src/cordvip_geometry/camera.py) 包含 RGB、对齐到彩色图的米制深度、相机内参与畸变参数、来源帧号和时间戳。

| 阶段 | 核心模块 | 处理方式 |
| --- | --- | --- |
| 首帧定位 | [Grounding DINO 与 SAM2](src/cordvip_geometry/segmentation.py) | 根据英文描述定位并分割物体，每条描述需唯一匹配一个目标 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 结合网格、掩码和 RGB-D 估计初始位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 与 [Kalman 滤波](src/cordvip_geometry/kalman.py) | 传播掩码，预测物体运动，再由 FoundationPose++ 细化位姿 |

首帧调用 `initialize`，后续每个新相机帧调用 `track`。初始定位失败的物体会在后续帧重试。掩码或有效深度不足时，该物体在本帧没有位姿输出。位姿异常或物体中心偏离深度观测时，默认尝试重新配准，恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

`SceneResult.poses` 只包含本帧接受的位姿，可能缺少个别物体。`quality` 和 `failures` 分别给出质量指标和缺失原因。

## 安装

以下命令均在 [DexMani Real 仓库根目录](../../README.md#安装与配置)运行。按需选择安装步骤。离线标注和在线部署共用 RGB-D 跟踪环境。

### 从已有 CAD 生成模板

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

按[任务资产说明](../../docs/object_reconstruction.md#准备任务资产)放置米制网格，再运行主项目的网格准备与模板采样脚本。这一步无需下载模型。

### RGB-D 跟踪

激活已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境。准备 Git 和 C++ 编译器，确保该环境内有 CUDA 编译器与头文件。[安装脚本](scripts/install_perception.sh)复用已安装的基础包版本，获取跟踪源码并编译扩展。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

下载命令将 Grounding DINO、SAM2.1 和 Cutie 的权重保存到 `third_party/weights/`。另按 [FoundationPose++ 安装说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)准备两组位姿模型权重。

在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下放置 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 两个目录，各含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

在上述跟踪环境中安装 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py) 并下载形状模型。重建使用分割模型和形状模型，跟踪时才需要位姿模型权重。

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
