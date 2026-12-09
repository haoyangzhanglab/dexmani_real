# 物体重建与 HOI

手物交互（HOI）使用机械臂基座坐标系下的米制点云。手部点云由实测臂手关节和 XHand 连杆模板生成。物体点云由 RGB-D 跟踪位姿、相机外参与物体表面模板生成。

## 实验流程

### 1. 准备任务资产

在任务目录的 `task.json` 中列出物体。各物体可提供已有的米制 CAD（`<物体名>/mesh/mesh_m.obj`），或提供参考图（默认 `<物体名>/reference.jpg`）并填写定标参数 `scale_to_meters`，或 `size_axis` 与 `size_meters`。使用跟踪或参考图重建前，先安装相应的后端依赖。[任务目录示例](../assets/pointcloud_template/object/pnp_apple_banana/task.json) · [感知后端安装](../third_party/cordvip_geometry/README.md#安装)

```bash
task_dir=/path/to/task-assets
python scripts/cordvip/prepare_task.py --task-dir "$task_dir"
python scripts/cordvip/sample_template.py --task-dir "$task_dir"
```

准备脚本输出各物体的 `mesh_tracking.obj`，采样脚本生成 `hoi/template.npz`。任务中的所有物体合计 1024 点。采样脚本默认复用已有模板，`--overwrite` 可显式重新采样。训练和部署应使用同一份模板，保留物体顺序及点序。

### 2. 标注 Raw 并导出

将任务目录和含 RGB-D 与相机外参的 Raw 传给标注脚本。结果写入各录制目录的 `hoi.h5`，与原始观测行对齐。

```bash
python scripts/cordvip/annotate_episodes.py episodes/my_task --task-dir "$task_dir"
```

`--repair-gaps` 可尝试修补同一连续段中两侧都有有效观测的短缺口。已有标注可用 `--overwrite` 显式重算。导出 `object_pointcloud` 时使用这些标注。仅使用 `hand_pointcloud` 时，实测关节和手部模板即可生成特征。[导出训练数据](data.md#导出训练数据)

### 3. 在线部署

用 `--task-dir` 为策略指定离线标注时使用的任务资产，使在线观测和训练数据共享模板、点序与坐标系。[策略部署](policy_deployment.md)
