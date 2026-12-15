# 物体重建与手物交互点云

三种点云都在 xArm7 基座系下表示，位置单位为米。**只有 `object_pointcloud` 需要物体网格和位姿跟踪。** 手物交互（HOI）策略通常将手部和物体点云配对使用。

| 观测 | 表示的表面 | 生成方式 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，含颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪、滤波和采样 |
| `hand_pointcloud` | XHand 各连杆 | 用实测臂手关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 用 RGB-D 跟踪各物体位姿，变换任务模板 |

手部和物体模板都保留固定点序，同一索引跨帧对应同一表面点。手部默认 1024 点。若修改 `hand_pointcloud.num_points`，用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 的 `--num-points` 生成对应模板。

## 实验流程

每个任务准备一套米制网格和点云模板。离线标注和在线部署共用这套资产。[几何后端](../third_party/cordvip_geometry/README.md)估计物体到彩色相机的位姿，DexMani Real 再用相机外参将模板点[变换到基座系](../dexmani_real/perception/hoi.py)。下式中的点使用齐次坐标。

```text
p_base = T_base_from_color @ T_color_from_object @ p_object
```

### 准备任务资产

以 `assets/pointcloud_template/object/pick_apple/` 为任务目录，在其中创建 `task.json`。每个物体对应一个以 `name` 命名的子目录。英文 `prompt` 省略时使用 `name`。在多物体场景中，每条描述应能唯一定位一个目标。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有米制 CAD**　安装[网格依赖](../third_party/cordvip_geometry/README.md#从已有-cad-生成模板)，将米制三角网格放在 `apple/mesh/mesh_m.obj`。已有网格优先于参考图。尺寸字段可省略，提供时用于核对。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放在 `apple/reference.jpg`。上例按网格 X 轴的实测宽度 8 cm 定标，需换成实际尺寸。

从仓库根目录运行，后续步骤沿用同一个 `task_dir`。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)在跟踪网格表面做最远点采样，按物体顺序写入 `hoi/template.npz`。所有物体合计 1024 点，每个物体至少 64 点，其余按表面积分配。

[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/)包含清单、参考图和模板。仓库未包含对应的 OBJ 网格，换机器时需一并复制或重新生成。更换网格后重新运行准备脚本，并为模板采样和离线标注命令加 `--overwrite`。

### 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 含 RGB-D 和采集时的相机外参。[标注脚本](../scripts/hoi/annotate_episodes.py)将模板、逐帧相机系物体位姿和有效标记写入每份 Raw 的 `hoi.h5`。导出时再变换为每行 `1024 × 3` 的基座系物体点云。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/pick_apple_hoi.zarr
```

[离线标注](../dexmani_real/perception/annotation.py)对同一相机帧只跟踪一次。短暂漏检时，可以沿用同一连续段内最近一次直接观测到的完整场景。有效期从原始相机时间起算，`execution.hoi_max_age_s` 默认 0.25 秒。

`--repair-gaps` 可用同段内前后相距不超过 1 秒的有效观测尝试回补缺失位姿。**回补使用未来帧，仅适用于离线标注。** 导出物体点云时，任一行仍有无效物体位姿就会排除整份 Raw。比较实验时应注明是否回补，并[核对入选数据](data.md#核对训练集)。

重复标注会复用与模板、标定、录制时间和跟踪设置匹配的结果。更换提示词、网格或模型权重，或已有标注信息不全时，用 `--overwrite` 重新标注。

### 训练 CordViP

当前 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的 CordViP 使用关节状态、手部点云和物体点云，只支持关节动作标签 `action`。以下命令在训练环境中从 DexMani Real 根目录运行。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action
```

### 在线部署

在[策略评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令中加入 `--task-dir "$task_dir"`。连接设备前，程序会核对检查点与现场的模板摘要、物体顺序和点数。任一项缺失或不一致都会中止启动。

[在线跟踪](../dexmani_real/perception/online.py)仅在同一帧内所有任务物体的位姿都有效时更新点云。上一份完整点云过期后，策略暂停并等待跟踪恢复。
