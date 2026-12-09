# cordvip_geometry

`cordvip_geometry` 为 DexMani Real 提供单图网格重建和多物体 RGB-D 位姿跟踪。主项目负责组织任务资产、采样固定点云模板，并将跟踪结果用于离线标注和在线策略观测。[主项目实验流程](../../docs/object_reconstruction.md#实验流程)

## 核心模块

| 模块 | 职责 |
| --- | --- |
| 物体检测与分割 | Grounding DINO 按文本提示定位物体，SAM2 提取前景掩码。 |
| 单图重建 | Hunyuan3D 从分割后的参考图生成网格，再按实测尺寸转换为米制网格。 |
| 位姿估计 | Cutie 传播物体掩码，FoundationPose++ 用 RGB-D 与米制网格估计 6D 位姿。 |
| 场景跟踪 | 管理各物体的初始化、几何检查和恢复，输出当前帧有效物体在相机坐标系中的位姿。 |

## 跟踪流程

1. **初始化。** 检测并分割尚未成功注册的物体，再用掩码、RGB-D 和米制网格估计初始位姿。各物体独立初始化。
2. **连续跟踪。** Cutie 更新掩码，FoundationPose++ 细化位姿。通过检查的结果用于更新跟踪状态。遮挡或有效深度不足时，当前帧的该物体无有效输出。
3. **恢复。** 位姿失效后继续传播掩码，观测充分时重新注册并验证位姿。恢复依赖 Cutie 再次提供有效掩码。[RGBTrack 的 RGB-D 恢复实现](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)

在线部署仅发布同一帧中所有任务物体都有效的点云，并按原始相机时间判断时效。

## 安装

### RGB-D 跟踪

使用具备 PyTorch、torchvision、NumPy 和 Transformers 的 Conda 环境。已验证的基础环境为 PyTorch 2.4.1（CUDA 12.4）、torchvision 0.19.1、NumPy 1.26.4、Transformers 4.48.0。编译 CUDA 扩展还需要 C++ 编译器及 Conda 环境中的 CUDA 编译器和头文件。

激活环境后，从 DexMani Real 仓库根目录运行。安装脚本会检出固定版本的依赖，下载命令获取 Grounding DINO、SAM2 和 Cutie 权重。[安装脚本](scripts/install_perception.sh)

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

另将 FoundationPose 的 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 权重目录放入 `third_party/FoundationPose-plus-plus/FoundationPose/weights/`。每个目录须有 `config.yml` 与 `model_best.pth`。[FoundationPose++ 权重下载说明](https://github.com/teal024/FoundationPose-plus-plus/blob/58aa7154de23ae86d542366858fc6bcca3b747b0/Install.md)

### 可选单图重建

完成跟踪安装后，在同一环境安装 Hunyuan3D 依赖和重建权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

用 `reconstruct` 从参考图生成网格。下例演示按 X 轴实测尺寸定标，输出 `mesh_unscaled.obj` 和 `mesh_m.obj`。

```bash
python -m cordvip_geometry reconstruct --image /path/to/reference.jpg \
  --prompt apple --output /path/to/mesh --size-axis x --size-meters 0.08
```

## 复核跟踪结果

离线标注时分别查看直接跟踪、短时保持和缺口修补的结果。评估在线可用性时，从录像首帧起按相机时间连续回放，记录首次新鲜输出时间与全程时效合格率。位姿精度应使用独立的真实位姿标注评估。[离线标注步骤](../../docs/object_reconstruction.md#实验流程)
