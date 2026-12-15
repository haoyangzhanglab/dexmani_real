# 物体重建与手物交互点云

三种点云都以米为单位，坐标位于 xArm7 基座系。**只有 `object_pointcloud` 需要任务网格和物体跟踪。**

| 观测字段 | 表示的表面 | 生成方式 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，含颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪、滤波和采样 |
| `hand_pointcloud` | XHand 各连杆 | 用实测臂手关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务中各物体的网格表面 | 用 RGB-D 估计每个物体的位姿，变换物体模板 |

手物交互（HOI）通常组合后两种点云。手部与物体模板都保留固定点序，同一索引跨帧对应同一表面点。手部默认有 1024 点，若修改 `hand_pointcloud.num_points`，用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 的 `--num-points` 生成对应模板。

## 实验流程

每个任务准备一套米制网格和点云模板，离线标注和在线部署共用。对每个模板点，先用跟踪位姿变换到彩色相机系，再用相机外参变换到基座系。用齐次坐标表示时，[坐标变换](../dexmani_real/perception/hoi.py)的顺序如下。

```text
p_base = T_base_from_color @ T_color_from_object @ p_object
```

### 准备任务资产

以 `assets/pointcloud_template/object/pick_apple/` 为任务目录，在其中创建 `task.json`。每个物体对应一个以 `name` 命名的子目录。英文 `prompt` 省略时使用 `name`，多物体场景中的每条描述应唯一定位一个物体。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有米制 CAD**　安装[网格依赖](../third_party/cordvip_geometry/README.md#从已有-cad-生成模板)，将单个米制三角网格放在 `apple/mesh/mesh_m.obj`。该文件优先于参考图，尺寸字段可省略，提供时仅用于核对。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放在 `apple/reference.jpg`。示例按网格 X 轴的实测宽度 8 cm 定标，也可改用 `scale_to_meters` 指定比例。

从仓库根目录运行，后续步骤沿用同一个 `task_dir`。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)在跟踪网格表面做最远点采样，按物体顺序写入 `hoi/template.npz`。**所有物体合计 1024 点**，每个物体至少 64 点，其余按表面积分配。

[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/)包含清单、参考图和模板。仓库未包含对应的 OBJ 网格，换机器时需一并复制或重新生成。更换网格后，重新生成跟踪网格，并为模板采样和离线标注命令加 `--overwrite`，避免沿用旧结果。

### 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 Raw 含 RGB-D 和采集时的相机外参。[标注脚本](../scripts/hoi/annotate_episodes.py)将位姿、有效性和物体点云逐行写入每份 Raw 的 `hoi.h5`。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state hand_pointcloud object_pointcloud action_ee \
  --output datasets/pick_apple_hoi.zarr
```

[离线标注](../dexmani_real/perception/annotation.py)对同一相机帧只跟踪一次。短暂漏检时，可沿用同一连续段内最近一次直接观测到的完整场景。有效期从原始相机时间起算，`execution.hoi_max_age_s` 默认 0.25 秒。

`--repair-gaps` 可用同段内前后相距不超过 1 秒的有效观测尝试回补缺失位姿。**回补使用未来帧，仅适用于离线标注。** 导出物体点云时，任一行仍有无效物体位姿就会排除整份 Raw。比较实验时应注明是否回补，并[核对入选数据](data.md#核对训练集)。

### 在线部署

在[策略评估](policy_deployment.md)或 [DAgger](dagger.md) 命令中加入 `--task-dir "$task_dir"`。[在线跟踪](../dexmani_real/perception/online.py)仅在同一帧中所有任务物体的位姿都有效时更新点云。上一份完整点云过期后，策略暂停并等待跟踪恢复。
