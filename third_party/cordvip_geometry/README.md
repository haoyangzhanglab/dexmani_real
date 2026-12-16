# cordvip_geometry

`cordvip_geometry` 为 DexMani Real 准备米制物体网格，并结合 RGB-D 序列跟踪物体的六自由度位姿。网格可来自 CAD 或经实测尺寸定标的单图重建结果。

**后端输出物体系到彩色相机系的变换 `T_color_from_object`**，形状为 4 × 4，平移单位为米。DexMani Real 负责采样表面模板、应用相机外参和生成基座系点云。准备任务、标注示教或部署策略请看[手物交互点云指南](../../docs/object_reconstruction.md)。

## 位姿估计流程

| 阶段 | 核心模块 | 作用 |
| --- | --- | --- |
| 首帧分割 | [Grounding DINO 与 SAM2.1](src/cordvip_geometry/segmentation.py) | 按英文描述定位并分割目标。每条描述需要唯一匹配一个物体 |
| 初始配准 | [FoundationPose++](src/cordvip_geometry/foundationpose.py) | 结合米制网格、掩码和 RGB-D 估计物体位姿 |
| 连续跟踪 | [Cutie](src/cordvip_geometry/cutie.py) 与 [Kalman 滤波](src/cordvip_geometry/kalman.py) | 传播掩码并预测运动，再由 FoundationPose++ 细化位姿 |

[SceneTracker](src/cordvip_geometry/tracking.py) 为每个物体独立维护跟踪状态。首帧未定位的物体会在后续帧重试。跟踪偏离深度观测时可重新配准，恢复方法参考 [RGBTrack](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)。

### 输入与输出

| 接口 | 约定 |
| --- | --- |
| [RGBDFrame](src/cordvip_geometry/camera.py) | RGB、对齐到彩色图的米制深度、内参和畸变参数，以及相机来源帧号和时间戳 |
| `initialize(frame, prompts)` | 开始一段新序列，处理首帧。`prompts` 的物体名与网格清单一致 |
| `track(frame)` | 每个新相机帧调用一次。来源帧号严格递增，纳秒时间戳不倒退，同一段内相机参数保持不变 |
| `SceneResult` | `poses` 仅包含本帧通过检查的物体位姿，`failures` 给出缺失原因，`quality` 提供质量指标 |

单个物体跟踪失败时，其他物体仍可返回位姿。是否沿用较早的完整场景由 DexMani Real 的[离线标注](../../docs/object_reconstruction.md#标注与导出)或[在线部署](../../docs/object_reconstruction.md#在线部署)决定。

## 安装

以下命令从 [DexMani Real 仓库根目录](../../README.md#安装与配置)运行。用现有 CAD 生成模板只需 CPU 和网格依赖。离线标注与在线部署共用 RGB-D 跟踪环境。

### 米制网格

```bash
python -m pip install -e 'third_party/cordvip_geometry[cloud]'
```

已有米制网格时，按[任务资产说明](../../docs/object_reconstruction.md#准备任务资产)放置 `mesh_m.obj`。若原网格以毫米为单位，下面的命令将其[转换为米](src/cordvip_geometry/mesh.py)，直接写入 `pick_apple` 任务的 `apple/mesh/mesh_m.obj`。

```bash
python -m cordvip_geometry scale --mesh /path/to/mesh_mm.obj \
  --scale-to-meters 0.001 --output assets/pointcloud_template/object/pick_apple/apple/mesh
```

### RGB-D 跟踪

激活已安装 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境。准备 Git、C++ 编译器以及环境内的 CUDA 编译器和头文件。先用[安装脚本](scripts/install_perception.sh)获取源码并编译扩展，再[下载](src/cordvip_geometry/weights.py) Grounding DINO、SAM2.1 和 Cutie 权重到 `third_party/weights/`。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

按 [FoundationPose++ 安装说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)另行准备两组位姿模型权重。每个目录需包含 `config.yml` 和 `model_best.pth`。

```text
third_party/FoundationPose-plus-plus/FoundationPose/weights/
├── 2023-10-28-18-33-37/
└── 2024-01-11-20-02-45/
```

### 可选单图重建

在上述环境中增加 [Hunyuan3D-2.1](src/cordvip_geometry/reconstruction.py)。单图重建使用分割和形状模型，跟踪时才需要位姿模型权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

完成后按[任务资产说明](../../docs/object_reconstruction.md#准备任务资产)提供参考图和尺寸即可。单独处理一张图时也可运行 `python -m cordvip_geometry reconstruct --help` 查看输入选项。
