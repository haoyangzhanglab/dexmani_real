# cordvip_geometry

`cordvip_geometry` 用米制网格和 RGB-D 图像估计物体的 6D 位姿，输出**物体系到彩色相机系**的变换。网格可以来自 CAD，也可以从单张照片重建。

DexMani Real 负责采样表面点，并结合跟踪位姿和相机外参生成基座系点云。完整实验步骤见[物体重建与手物交互点云](../../docs/object_reconstruction.md#实验流程)。

## 核心模块

| 阶段 | 模块与方法 | 输出 |
| --- | --- | --- |
| 检测与分割 | [Grounding DINO 与 SAM2](src/cordvip_geometry/segmentation.py) 根据英文描述定位并分割物体 | 前景掩码 |
| 单图重建 | [Hunyuan3D](src/cordvip_geometry/reconstruction.py) 根据前景图生成网格，再按实测尺寸或比例[定标](src/cordvip_geometry/mesh.py) | 米制网格 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 传播掩码，[FoundationPose++](src/cordvip_geometry/foundationpose.py) 结合网格与 RGB-D 估计位姿 | 每帧各物体的旋转和平移 |

## 跟踪流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护位姿。输入 [RGBDFrame](src/cordvip_geometry/camera.py) 包含彩色图、对齐到彩色图的米制深度、相机参数、来源帧号和时间戳。支持无畸变和 Brown–Conrady 两种相机模型。

1. 首帧调用 `initialize`，检测并分割各物体，将网格与深度观测配准。未能定位的物体在后续帧重试。
2. 后续帧调用 `track`，更新掩码并以运动预测为起点细化位姿。掩码或有效深度不足时，该物体在本帧没有位姿输出。
3. 若候选位姿异常或物体中心与观测深度明显不符，跟踪器默认继续传播掩码，待观测充分后尝试重新配准。恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

`SceneResult.poses` 只包含本帧接受的位姿，`quality` 和 `failures` 分别给出质量指标和缺失原因。主项目的[在线跟踪](../../dexmani_real/perception/online.py)只在同一帧中所有任务物体的位姿都有效时更新点云。

## 安装

在[主项目环境](../../README.md#安装与配置)中，从 DexMani Real 仓库根目录运行下列命令。仅处理 CAD 时完成第一步即可。

### 从已有 CAD 生成模板

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

将米制三角网格保存到物体目录下的 `mesh/mesh_m.obj`。[prepare_task.py](../../scripts/hoi/prepare_task.py) 读取源网格，必要时简化后生成 `mesh_tracking.obj`。用源网格核对尺寸，用跟踪网格[采样模板](../../scripts/hoi/sample_template.py)和估计位姿。

### RGB-D 跟踪

离线标注与在线跟踪共用这套依赖。先激活 Conda 环境，准备 C++ 编译器和环境内的 CUDA 编译器与头文件。项目使用 PyTorch 2.4.1（CUDA 12.4）、torchvision 0.19.1、NumPy 1.26.4 和 Transformers 4.48.0。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

[安装脚本](scripts/install_perception.sh)获取跟踪源码并编译扩展。下载命令准备 Grounding DINO、SAM2 和 Cutie 的权重。另按 [FoundationPose++ 安装说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)获取两组位姿模型权重。

在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下放置 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 两个目录，各含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

先安装 [RGB-D 跟踪依赖](#rgb-d-跟踪)，再在同一环境安装 Hunyuan3D 并下载重建权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

单独检查一张照片时，下例选择检测置信度最高的候选，按网格 X 轴方向的实测宽度 8 cm 定标。输出目录包含未定尺度的 `mesh_unscaled.obj` 和米制的 `mesh_m.obj`。

```bash
python -m cordvip_geometry reconstruct --image /path/to/reference.jpg \
  --prompt "red apple" --headless --instance 0 \
  --size-axis x --size-meters 0.08 --output /path/to/mesh
```
