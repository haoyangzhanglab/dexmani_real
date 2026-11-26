# cordvip_geometry

为 DexMani Real 提供物体网格重建与多物体 RGB-D 位姿跟踪，供离线标注和在线部署复用。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| 物体检测与分割 | Grounding DINO 用文本提示定位物体，SAM2 提取前景掩码。 |
| 单图重建 | Hunyuan3D 从分割后的参考图生成网格，再按已知尺度转换为米制网格。 |
| 位姿估计 | Cutie 提供二维框与掩码，FoundationPose++ 结合 RGB-D 和物体网格估计 6D 位姿。 |
| 场景跟踪 | 管理多物体的初始化、几何验证与恢复，输出逐物体的局部到相机位姿与有效性。 |

## 跟踪与恢复

初始化先检测并分割物体，再结合米制网格与 RGB-D 注册初始位姿。跟踪时，Cutie 逐帧输出掩码和二维框，6D Kalman 按相机时间差预测居中网格位姿，再通过合批 refinement 细化。深度与 Cutie 掩码用于逐帧验证，仅验证通过的位姿更新滤波历史。持续失跟可触发重新检测和注册。

## 质量检查

将候选位姿下的米制网格投影到相机，比较渲染深度与实测深度，有当前掩码时同时检查可见轮廓。验证考虑运动连续性和前景遮挡，区分观测证据不足与有充分证据的几何矛盾。

任务资产管理、固定点云模板和 HOI 标注由主项目负责。 [主项目实验流程](../../docs/object_reconstruction.md#实验流程) · [后端安装脚本](scripts/install_perception.sh)

## FoundationPose++ 安装

源码固定为 [teal024/FoundationPose-plus-plus 的 58aa7154](https://github.com/teal024/FoundationPose-plus-plus/tree/58aa7154de23ae86d542366858fc6bcca3b747b0)。
在现有 `real_robot` 环境运行：

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

将 FoundationPose 官方权重的 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45`
两个目录放入 `third_party/FoundationPose-plus-plus/FoundationPose/weights/`，各目录包含
`config.yml` 和 `model_best.pth`。下载位置见固定版本上游的 `Install.md`。
Cutie 权重由下载命令保存到 `third_party/weights/cutie/cutie-base-mega.pth`。
推理不自动下载模型；完整 Cutie checkpoint 直接初始化网络，无需另下载 ResNet 权重。

默认启用 `kalman_enabled`，测量噪声比例为 `0.05`，注册／跟踪迭代数为 `10/3`。
Cutie 共用模型与同帧特征，每个对象独立保存记忆；重注册重置该对象状态。
新 episode 清空记忆；已验证的位姿由 SceneTracker 单独管理，refinement 只返回候选。
离线缺口修补只细化显式种子，不更新在线状态。
重新标注默认不会覆盖已有文件。

推理补丁保留项目原有合批裁剪及网络优化；另外关闭 Cutie 骨干隐式下载，
并为上游 Kalman 处理零角度噪声与按秒计算的时间步。无需 Qwen、SAM-HQ 或 Amodal 服务。

## 验证

在项目根目录运行 `python -m pytest -p no:cacheprovider tests/test_pose_tracking.py -q`。
测试覆盖 Cutie 阈值处理与循环状态隔离、Euler 等价表示及奇异点、变帧间隔、
候选接受／拒绝和非居中网格的坐标转换。

在线验收从录像第 0 帧开始，按记录的相机时间连续送入真实 HOI worker；
初始化期间不冻结图像，不预选成功帧。除有效发布的延迟外，同时记录首次有效输出、
全程时效合格率和最长不可用时段。单独的发布延迟不能说明整段流程可用。

2026-11-26 在 RTX 4090 上按上述连续输入方式复核（640×480，保留原始约 15 Hz 时间间隔）：

| 场景 | 总时长 | 首次有效发布 | 全程时效合格率 | 最长不可用时段 | 有效发布年龄 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| close_bucket | 22.42 s | 20.27 s | 9.35% | 20.34 s | 62 ms |
| pnp_apple_banana | 19.49 s | 4.45 s | 68.91% | 4.52 s | 76 ms |

结果表明正常发布速度足够，但初始化和恢复仍限制完整场景可用率，尤其是 close_bucket；
当前不能据此认定实时部署验收通过。几何验证阈值及 0.25 秒时效要求未放宽。

同一环境通过正式 `annotate_episodes.py --repair-gaps` 入口重新生成并用 RawReader 校验：
close_bucket 为 360 行、完整场景有效率 94.72%；pnp_apple_banana 为 313 行、93.93%。
这些离线结果包含缺口修补，不能替代在线时效验收。验证产物写在临时目录，原标注未覆盖。
