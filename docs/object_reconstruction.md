# 物体重建与手物交互点云

三种点云都使用 xArm7 基座坐标系，位置单位为米。**只有物体点云需要准备任务网格和运行跟踪器。**

| 观测字段 | 表示什么 | 如何生成 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景表面，带颜色 | 将 RGB-D 投影到基座系，再裁剪、滤波和采样 |
| `hand_pointcloud` | 手部各连杆的表面 | 用实测臂手关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务中各物体的表面 | 从 RGB-D 估计物体位姿，变换任务模板 |

手物交互（HOI）通常组合后两种点云。手和物体的模板都保留固定点序，同一索引可跨帧对应到同一表面点。手部模板默认有 1024 点。修改 `hand_pointcloud.num_points` 时，用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 的 `--num-points` 生成对应模板。

## 实验流程

先为任务准备一套米制跟踪网格和点云模板。离线时逐份标注 Raw，导出训练集。在线时复用同一套资产和[坐标变换](../dexmani_real/perception/hoi.py)，将物体局部点先变换到彩色相机系，再通过外参变换到基座系。

### 准备任务资产

`--task-dir` 指向包含 `task.json` 的目录。每个物体有一个以 `name` 命名的子目录。`prompt` 是用于检测的英文描述，省略时使用 `name`。多物体场景中，每条描述应能唯一确定一个物体。

以下示例用网格 X 轴方向的实测宽度 8 cm 为苹果定标。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有米制 CAD** 时，安装[几何依赖](../third_party/cordvip_geometry/README.md#从已有-cad-生成模板)，将网格放在 `apple/mesh/mesh_m.obj`。脚本优先读取它。尺寸字段可以省略，指定后会核对网格尺寸。
- **只有参考图** 时，安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放在 `apple/reference.jpg`。按示例提供实测尺寸，或改用 `scale_to_meters` 指定缩放因子。

从仓库根目录运行以下命令，后续标注和部署沿用同一个 `task_dir`。

```bash
task_dir=/path/to/task-assets
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备网格](../scripts/hoi/prepare_task.py)后，每个物体目录下会有 `mesh/mesh_tracking.obj`。[模板采样](../scripts/hoi/sample_template.py)为每个物体保留至少 64 点，其余按表面积分配，再做最远点采样。**所有物体合计 1024 点**。`hoi/template.npz` 保存物体顺序、各物体的点区间和局部坐标。

仓库中的[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/)包含清单、参考图和模板。网格仅保存在本地，换机器复现实验时需一并复制。更换网格后重新运行准备脚本，给采样脚本加 `--overwrite` 重建模板，并重新标注对应录制。

### 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 Raw 包含 RGB-D 与采集时的相机外参。[标注脚本](../scripts/hoi/annotate_episodes.py)将物体位姿、有效性和点云逐行写入每份 Raw 的 `hoi.h5`。默认复用已有标注，需要重算时加 `--overwrite`。

```bash
python scripts/hoi/annotate_episodes.py episodes/my_task --task-dir "$task_dir"
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/my_task_hoi.zarr
```

[离线标注](../dexmani_real/perception/annotation.py)对重复使用的相机帧只跟踪一次。短暂漏检时，可沿用同一连续段内最近一次直接观测到的完整场景。有效期从原始相机时间起算，`execution.hoi_max_age_s` 默认为 0.25 秒。

可选的 `--repair-gaps` 使用同段内前后相距不超过 1 秒的有效观测，尝试逐物体回补。它用到未来帧，仅适用于离线标注。过期的相机帧仍然无效。导出 `object_pointcloud` 时，任一行有物体位姿无效都会排除整份 Raw。对比实验时应记录是否使用回补，并[核对入选轨迹](data.md#核对训练集)。

### 在线部署

在[评估](policy_deployment.md)或 [DAgger](dagger.md) 命令中加入 `--task-dir "$task_dir"`。[在线跟踪](../dexmani_real/perception/online.py)直接读取实时 RGB-D。只有同一帧中所有任务物体的位姿都有效，才会更新点云。上一份完整点云过期后，策略暂停并等待跟踪恢复。
