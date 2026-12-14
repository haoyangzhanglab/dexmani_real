# cordvip_geometry

`cordvip_geometry` 从单张照片重建米制网格，并用 RGB-D 跟踪物体相对于彩色相机的 6D 位姿。已有米制 CAD 时可以跳过重建。

DexMani Real 负责组织任务资产、采样表面点，并将跟踪结果转换为机器人基座系下的点云。完整实验步骤见[物体重建与手物交互点云](../../docs/object_reconstruction.md#实验流程)。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| [检测与分割](src/cordvip_geometry/segmentation.py) | Grounding DINO 根据英文描述定位物体，SAM2 根据检测框生成掩码 |
| [单图重建](src/cordvip_geometry/reconstruction.py)与[尺度转换](src/cordvip_geometry/mesh.py) | Hunyuan3D 从前景图生成网格，再按实测尺寸或缩放因子换算为米 |
| [掩码传播](src/cordvip_geometry/cutie.py)与[位姿估计](src/cordvip_geometry/foundationpose.py) | Cutie 在连续帧间传播掩码，FoundationPose++ 结合网格和 RGB-D 估计位姿 |

## 跟踪流程

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护跟踪状态。输入 [RGBDFrame](src/cordvip_geometry/camera.py) 包含彩色图、对齐到彩色图的米制深度、相机参数、来源帧序号和时间戳。

1. 首帧用 `initialize` 检测并分割物体，再用网格和深度估计初始位姿。未成功初始化的物体会在后续帧重试。
2. 后续帧用 `track` 更新掩码，在运动预测的基础上细化位姿。掩码或有效深度不足时，该物体在本帧没有位姿输出。
3. 候选位姿异常或物体中心与观测深度明显不符时，默认进入恢复状态。跟踪器继续传播掩码，观测充分时尝试重新注册。恢复过程参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

`SceneResult.poses` 仅包含本帧接受的物体位姿，变换方向为物体系到相机系。`quality` 记录质量指标，`failures` 说明缺失原因。主项目[在线生成点云](../../dexmani_real/perception/hoi_worker.py)时要求同一帧的所有物体都有有效位姿。

## 安装

先准备[主项目环境](../../README.md#安装与配置)，以下命令均从 DexMani Real 仓库根目录运行。

### 从已有 CAD 生成模板

从米制 CAD 生成跟踪网格和点云模板，只需安装几何依赖，无需下载模型。

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

### RGB-D 跟踪

项目的 Conda 环境使用 PyTorch 2.4.1（CUDA 12.4）、torchvision 0.19.1、NumPy 1.26.4 和 Transformers 4.48.0。编译扩展还需要 C++ 编译器以及环境中的 CUDA 编译器和头文件。

激活环境后运行[安装脚本](scripts/install_perception.sh)，再下载 Grounding DINO、SAM2 和 Cutie 的权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

另按 [FoundationPose++ 说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)下载两组权重。在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下放置 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 两个目录，每个目录包含 `config.yml` 和 `model_best.pth`。

### 可选单图重建

先安装 [RGB-D 跟踪依赖](#rgb-d-跟踪)，再在同一环境安装 Hunyuan3D 并下载重建权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

批量准备任务时使用主项目的 [prepare_task.py](../../scripts/hoi/prepare_task.py)。单独检查一张参考图时，可用下面的命令选择检测得分最高的候选，按网格 X 轴宽度 8 cm 定标。输出包括原始网格 `mesh_unscaled.obj` 和米制网格 `mesh_m.obj`。

```bash
python -m cordvip_geometry reconstruct --image /path/to/reference.jpg \
  --prompt "red apple" --headless --instance 0 \
  --size-axis x --size-meters 0.08 --output /path/to/mesh
```
