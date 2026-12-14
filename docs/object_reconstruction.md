# 物体重建与手物交互点云

手物交互（HOI）由两组固定点序的点云表示，均在 xArm7 基座坐标系下，单位为米。`hand_pointcloud` 由实测臂手关节和 XHand 连杆模板生成，`object_pointcloud` 由物体网格和 RGB-D 跟踪位姿生成。

**只有 `object_pointcloud` 需要任务资产和跟踪。** 使用手部点云或 RGB-D 场景点云 `point_cloud` 时，可直接[导出训练数据](data.md#导出训练数据)。

## 实验流程

### 1. 准备任务资产

一个任务目录存放一份 `task.json` 和每个物体的同名子目录。`name` 标识物体，`prompt` 是用于检测的英文描述，省略时取 `name`。下面以沿网格 X 轴实测宽度为 8 cm 的苹果为例。多物体任务可参考[苹果、香蕉与碗的清单](../assets/pointcloud_template/object/pnp_apple_banana/task.json)。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有米制 CAD** 时，安装[几何依赖](../third_party/cordvip_geometry/README.md#从已有-cad-生成模板)，将网格放在 `apple/mesh/mesh_m.obj`。脚本优先使用该网格。尺寸可省略，填写后会核对网格尺度。
- **从参考图重建** 时，安装[重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放在 `apple/reference.jpg`。用 `size_axis` 和 `size_meters` 指定实测尺寸，或用 `scale_to_meters` 指定缩放因子。

从仓库根目录运行下面两步。`task_dir` 指向包含 `task.json` 的目录，后续标注和部署沿用它。

```bash
task_dir=/path/to/task-assets
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)按表面积分配点数，在各网格表面做最远点采样，所有物体合计 **1024 点**。`hoi/template.npz` 保存物体顺序、各物体的点区间和局部坐标。默认复用已有模板，更换网格后用 `--overwrite` 重新采样，并重新标注对应录制。

### 2. 标注 Raw 并导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 Raw 包含 RGB-D 和采集时的相机外参。[标注脚本](../scripts/hoi/annotate_episodes.py)把位姿、有效性和物体点云写入每份 Raw 的 `hoi.h5`，与控制行一一对应。已有标注默认复用，重算时给标注命令加 `--overwrite`。

```bash
python scripts/hoi/annotate_episodes.py episodes/my_task --task-dir "$task_dir"
python scripts/export_zarr.py episodes/my_task \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/my_task_hoi.zarr
```

[离线标注](../dexmani_real/perception/annotation.py)对每个相机帧只跟踪一次，按每行的观测时间判断结果是否仍有效。`execution.hoi_max_age_s` 默认是 0.25 秒。**已经过期的相机帧无法通过保持或回补恢复有效性。**

| 短暂漏检时 | 处理方法 | `hoi.h5` 中的 `tracking_config` 记录 |
| --- | --- | --- |
| 默认短时保持 | 沿用同段最近一次直接跟踪到的完整场景，保留原始相机时间 | `short_hold.held_rows` |
| 可选 `--repair-gaps` | 用同段前后相隔不超过 1 秒的有效观测逐物体回补。需要未来帧，仅限离线 | `offline_backtrack` |

导出 `object_pointcloud` 时，任一行有物体位姿无效都会排除整份 Raw。做对照实验时，请记录是否使用回补，并[核对实际入选的轨迹](data.md#核对训练集)。

### 3. 在线部署

在[策略部署](policy_deployment.md)或 [DAgger](dagger.md) 命令中加 `--task-dir "$task_dir"`，使用与训练数据一致的网格和模板。[在线跟踪](../dexmani_real/perception/hoi_worker.py)直接处理实时 RGB-D，只有同一帧的所有物体都有效时才发布新点云。上一份完整点云过期后，策略暂停并等待跟踪恢复。

离线标注与在线部署共用[坐标变换](../dexmani_real/perception/hoi.py)。物体局部点先由跟踪位姿变换到彩色相机系，再经相机外参变换到基座系。复用同一份模板，能让同一索引始终对应同一物体上的同一个表面点。
