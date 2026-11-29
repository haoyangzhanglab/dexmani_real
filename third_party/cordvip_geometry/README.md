# cordvip_geometry

为 DexMani Real 提供物体网格重建与多物体 RGB-D 位姿跟踪，供离线标注和在线部署复用。

## 核心模块

| 模块 | 职责 |
| --- | --- |
| 物体检测与分割 | Grounding DINO 用文本提示定位物体，SAM2 提取前景掩码。 |
| 单图重建 | Hunyuan3D 从分割后的参考图生成网格，再按已知尺度转换为米制网格。 |
| 位姿估计 | Cutie 提供二维框与掩码，FoundationPose++ 结合 RGB-D 和物体网格估计 6D 位姿。 |
| 场景跟踪 | 管理多物体的初始化、几何验证与恢复，返回当前帧接受的局部到相机位姿及其余对象的失败原因。 |

## 跟踪与恢复

新 episode 只重置一次。初始化检测并分割尚未建立可信位姿的物体，结合米制网格与 RGB-D 注册；按 scorer 排序检查全部候选，接受首个通过几何检查的位姿。已成功对象持续跟踪，检测缺失或注册失败不会清空其他对象。跟踪时，Cutie 逐帧输出原始掩码及其二维框，框中心同时用于粗位置检查和 Kalman 的 XY 输入。6D Kalman 按相机时间差预测居中网格位姿，再通过合批 refinement 细化。仅接受的位姿更新历史。失效恢复采用 RGBTrack 的 RGB-D 机制，失效期间继续传播 Cutie 掩码，重新可见后用少量旋转候选注册。

恢复算法依据 [RGBTrack 23e43f8 的 RGB-D 实现](https://github.com/GreatenAnoymous/RGBTrack/blob/23e43f832b82f4813d6ab72773779bf8d2ee4d83/estimater.py#L662)，掩码由现有 Cutie 提供。
`mask_area_threshold_px=40` 使用完整分辨率像素计数，面积不超过阈值或有效深度不足时跳过本帧，不触发重注册；
`max_center_l1_error_m=0.1` 比较居中网格位置与掩码框中心、有效实测深度中位数反投影位置。
失效后的每个掩码与深度充分的新帧，用 `recovery_hypotheses=10` 个均匀旋转候选及
`track_refine_iter` 次细化注册。恢复按 scorer 分数从高到低验证候选，接受首个同时通过中心与几何检查的位姿；第一名失败不会丢弃其余候选。
候选采样遵循上游实际代码；未采用 README 描述但 RGB-D 路径未调用的近邻旋转选择。
坐标只转换一次，恢复检查失败时继续保持失效，不继承上游无条件设置成功的行为。

DINO＋SAM2 只处理尚未初始化的对象。恢复没有重检测回退；Cutie 无法重新识别目标时会持续无效。
读取端以发布点云的原始相机时间检查时效，阈值由 `execution.hoi_max_age_s` 设置，默认 0.25 秒。

## 质量检查

将候选位姿下的米制网格投影到相机，比较渲染深度、实测深度与掩码轮廓，区分观测证据不足（`OCCLUDED`）和几何矛盾（`LOST`）。

- 初始化及恢复注册要求密集几何检查为 `VALID`；恢复还要求粗中心一致。
- 连续跟踪要求掩码和深度充分、位姿为有限刚体且中心位于相机前方、粗中心误差不超过阈值。密集几何 `LOST` 只保留为残差等诊断指标，不否决本帧；`OCCLUDED` 仍拒绝新位姿。
- 观测不足时保留上次接受的位姿、时间戳和滤波状态，下一帧继续原流程；已在恢复中的对象保持恢复状态。非法位姿或粗中心不一致才使正常跟踪进入恢复。

运动变化量仅用于诊断，没有未经测量的速度上限。在线仅发布同帧全部对象被接受的点云；发布本身表示完整观测，读取端继续检查 episode、来源帧和时效。

`SceneResult.poses` 是当前帧有效对象的唯一来源；主项目按模板顺序转换为位姿数组与逐物体 `object_valid`，供离线标注和在线完整场景判断使用。

任务资产管理、固定点云模板和 HOI 标注由主项目负责。 [主项目实验流程](../../docs/object_reconstruction.md#实验流程) · [后端安装脚本](scripts/install_perception.sh)

## 目录与安装

| `third_party/` 下的目录 | 内容 |
| --- | --- |
| `cordvip_geometry/` | 感知后端、安装脚本和上游补丁，由本仓库维护。 |
| `FoundationPose-plus-plus/`、`Grounded-SAM-2/`、`nvdiffrast/` | 安装脚本按固定版本检出的跟踪依赖。 |
| `Hunyuan3D-2.1/` | 可选的单图网格重建源码。 |
| `weights/` | Grounding DINO、SAM2、Cutie 和可选 Hunyuan3D 的本地权重。 |

### 跟踪依赖

源码固定为 [teal024/FoundationPose-plus-plus 的 58aa7154](https://github.com/teal024/FoundationPose-plus-plus/tree/58aa7154de23ae86d542366858fc6bcca3b747b0)。
已验证的 `real_robot` 基础环境使用 PyTorch 2.4.1（CUDA 12.4）、torchvision 0.19.1、NumPy 1.26.4 与 Transformers 4.48.0。
旋转候选聚类使用 NumPy。跟踪安装只编译 nvdiffrast，需要 C++ 编译器和 conda CUDA 工具链。
激活该环境后，从项目根目录运行以下命令。脚本将感知后端安装为可编辑包，供离线脚本和部署 worker 导入。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download
```

将 FoundationPose 官方权重的 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45`
两个目录放入 `third_party/FoundationPose-plus-plus/FoundationPose/weights/`，各目录包含
`config.yml` 和 `model_best.pth`。下载位置见固定版本上游的 `Install.md`。
在线部署和离线重算按安装布局预检：SAM2 配置取自 Grounded-SAM-2 工作树，Grounding DINO 使用下载清单中的单文件 `grounding-dino-base/model.safetensors`。Cutie 权重由下载命令保存到 `third_party/weights/cutie/cutie-base-mega.pth`。
推理不自动下载模型；完整 Cutie checkpoint 直接初始化网络，无需另下载 ResNet 权重。

默认启用 `kalman_enabled`，测量噪声比例为 `0.05`，注册／跟踪迭代数为 `3/3`。
Cutie 共用模型与同帧特征，帧处理结束即释放特征缓存。每个对象独立保存记忆，恢复注册保留该对象的 Cutie 记忆，并在接受恢复位姿后重新初始化 Kalman。
新 episode 清空记忆；已验证的位姿由 SceneTracker 单独管理，refinement 只返回候选。
离线缺口修补只细化显式种子，不更新在线状态。
重新标注默认不会覆盖已有文件。

推理补丁保留项目原有合批裁剪及网络优化；另外关闭 Cutie 骨干隐式下载，
并为上游 Kalman 处理零角度噪声与按秒计算的时间步。无需 Qwen、SAM-HQ 或 Amodal 服务。

### 可选网格重建

完成跟踪依赖安装后，在同一环境中运行以下命令安装 Hunyuan3D 并下载重建权重。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

`python -m cordvip_geometry reconstruct` 从参考图分割并生成 `mesh_unscaled.obj`。提供 `--scale-to-meters` 或一对 `--size-axis` 与 `--size-meters` 后，还会生成米制的 `mesh_m.obj`。

## 验证

在线验收从录像第 0 帧开始，按记录的相机时间连续送入真实 HOI worker；
初始化期间不冻结图像，不预选成功帧。除有效发布的延迟外，同时记录首次有效输出、
全程时效合格率和最长不可用时段。单独的发布延迟不能说明整段流程可用。

### 离线复核

将 `episode_dir` 指向一份已发布的 Raw，将 `task_dir` 指向对应任务资产。以下命令在临时副本上重算标注。

```bash
episode_dir=/path/to/raw/episode
task_dir=/path/to/task-assets
work_dir="$(mktemp -d)"
mkdir "$work_dir/episode"
cp -a -- "$episode_dir/." "$work_dir/episode/"
python scripts/cordvip/annotate_episodes.py "$work_dir/episode" \
  --task-dir "$task_dir" --repair-gaps --overwrite
```

直接跟踪有效率须在修补与短时保持前统计；后处理后的完整率不能替代在线可用率或真实位姿精度。
桶内壁拟合、香蕉姿态与手和水果遮挡碗仍是质量检查的重点。密集几何残差持续记录，
连续跟踪接受不表示初始化或恢复检查也会接受该位姿。
没有真实位姿标注时，不将任何检查通过率称为位姿精度。

### 2026-11-26 GPU 回放记录

相机与关节保留各自来源时间。本次两段 Raw 中相机与机械臂／手部时间差绝对值 P95 分别为
close_bucket 26.99／24.03 ms、pnp_apple_banana 30.18／22.73 ms；这是录制快照的异步时间差，
不包含在线视觉计算延迟，也不代表严格同步。

测试使用 RTX 4090 和 640×480 输入。两段原始录制分别为 360、313 行，初始化和跟踪各细化 3 次。

| 场景 | 直接跟踪完整率 | 修补与短时保持后完整率 |
| --- | ---: | ---: |
| close_bucket | 99.72%（359/360） | 100.00% |
| pnp_apple_banana | 100.00%（313/313） | 100.00% |

逐物体直接接受数：bucket 360、lid 359；apple、banana、bowl 各 313。
两段均无需离线回补。桶场景第 127 行使用一次整场景短时保持，输出经 RawReader 校验。

| 对象 | 接受帧深度残差中位数 | 深度残差 P95 |
| --- | ---: | ---: |
| bucket | 11.96 mm | 12.81 mm |
| lid | 5.37 mm | 22.77 mm |
| apple | 4.24 mm | 5.13 mm |
| banana | 5.97 mm | 11.03 mm |
| bowl | 7.02 mm | 11.71 mm |

此前严格连续检查下，bucket 与 banana 的残差中位数分别约 8.84、2.12 mm；
新方案接受更多几何不一致帧，也改变后续跟踪轨迹。残差增大是本次连续性取舍的实际代价。
抽查桶场景 0/126/127/128/250/359 行、水果场景 0/147/156/240/290/300 行叠加图，
未见身份互换；香蕉入碗后仍有轮廓偏差，桶体仍有网格拟合偏差。
桶盖第 127 行中心 L1 偏差为 0.1004 m，触发恢复；第 128 行恢复朝向跳变约 180°，
严格检查的旧实现同一行也存在该跳变。二维轮廓重合不能保证固定表面点对应关系正确，仍须验证朝向。
新结果其余对象未出现相邻接受位姿超过 90° 的跳变。

连续回放使用正式 worker，保持录像原始约 15 Hz 相机时间推进，模型加载与预热在计时前完成。
首次新鲜输出取首次满足 0.25 秒时效的时刻，而非初始化产生的旧帧首次发布时刻。

| 场景 | 首次新鲜输出 | 全程时效合格率 | 首次新鲜输出后最长不可用时段 | 发布年龄 P95 |
| --- | ---: | ---: | ---: | ---: |
| close_bucket | 1.54 s | 93.11% | 0 s | 57 ms |
| pnp_apple_banana | 2.08 s | 89.33% | 0 s | 74 ms |

最长不可用时段均发生在初始化阶段，分别为 1.54、2.08 秒；首次新鲜输出后未再出现超时缺口。
两任务均达到本轮首次新鲜输出不超过 3 秒、发布年龄 P95 不超过 100 ms 的目标。
时效按约 10 ms 采样统计；单轮连续回放不能证明真实位姿精度或实机部署通过，未执行机器人动作。

### 2026-11-28 资产核对与启动耗时

跟踪只读取任务准备阶段发布的网格。五件任务资产的采样直径与原计算一致，125 组旋转网格的候选矩阵和顺序逐项一致。模板采样、离线标注与部署使用相同的任务资产。[任务准备步骤](../../docs/object_reconstruction.md#实验流程)

RTX 4090 单 worker 回放中，准备好跟踪网格并卸载可选训练日志库 `wandb` 后，关桶盖和水果任务启动至就绪分别约 4.2 秒。就绪后按录像时间送帧，五轮首次新鲜输出中位数分别为 1.565 秒和 2.110 秒。
