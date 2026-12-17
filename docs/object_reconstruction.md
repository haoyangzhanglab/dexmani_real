# 物体重建与手物交互点云

CordViP 用实测关节状态、手部点云和物体点云描述抓握过程。三类点云都使用 xArm7 基座坐标系，位置单位为米。**只有 `object_pointcloud` 需要任务物体网格和位姿跟踪。**

| 观测 | 描述的表面 | 来源 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，含颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆 | 实测臂手关节的正运动学与[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 每个物体的跟踪位姿与固定的任务模板 |

## 物体点云的生成流程

每个任务只需采样一次物体表面。后续每帧由 [cordvip_geometry](../third_party/cordvip_geometry/README.md) 估计物体相对彩色相机的位姿，DexMani Real 再用相机外参将[模板点变换到基座系](../dexmani_real/perception/hoi.py)。下面用齐次坐标表示这两次变换。

```text
p_base = T_base_from_color @ T_color_from_object @ p_object
```

离线标注和在线部署复用相同的跟踪网格、模板和物体顺序。这样，同一个点索引在不同帧代表同一个物体表面点。手部模板也保留固定点序。改变 `hand_num_points` 时需用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 生成相应的手部模板。

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`，每个物体对应一个以 `name` 命名的子目录。`prompt` 默认取 `name`，每条英文描述应能唯一定位一个物体。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有 CAD**　按[米制网格说明](../third_party/cordvip_geometry/README.md#米制网格)将三角网格放到 `apple/mesh/mesh_m.obj`。尺寸字段可省略，保留时程序会核对网格尺寸。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放到 `apple/reference.jpg`。示例按网格 X 轴的实测宽度 8 cm 定标，请改成实物尺寸。已有米制网格时程序优先使用该网格。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)将所有物体的表面点按顺序写入 `hoi/template.npz`，合计 1024 点。仓库中的[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/)提供清单、参考图和模板，跟踪网格需另行准备。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 有 RGB-D 和采集时的相机外参。沿用上面的 `task_dir`，将 `episode` 换成实际录制目录。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
```

[离线标注](../dexmani_real/dataprocess/annotation.py)只对新相机帧运行跟踪，将模板、逐行相机系位姿和有效标记写入 `hoi.h5`。**导出 `object_pointcloud` 要求入选行的全部物体均有效。** 例如 `完整场景 32/35` 时，若缺失的 3 行都已被[动作筛选](data.md#选择动作监督)剔除，仍可导出其余有效行。纯观测和 `--supervision all` 会检查全部 35 行。导出后仍应抽看物体位置和朝向。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/pick_apple_hoi.zarr
```

导出器直接使用已有标注变换模板点。完成后[核对入选来源](data.md#核对训练集)。

**和 DP3、FlowMatch 对照时，建议三者共用一份 Zarr。** 仅导出场景点云时，物体标注缺失的 Raw 也可能入选。要保证三者拿到相同的示教，在上面 `--fields` 的同一行追加 `point_cloud rgb camera_intrinsic camera_extrinsic`，训练时各模型只读所需字段。

## 训练 CordViP

从本仓库根目录调用 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy)。CordViP 使用关节动作标签 `action`。将 `val` 换成与[基线实验](data.md#共用数据集训练-dp3-和-flowmatch)相同的留出来源 ID，并确认该来源通过了物体标注检查。

```bash
val=episode_20261209_100000
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action \
  dataset.val_episodes=0 "dataset.val_source_episodes=[$val]"
```

## 在线部署

在[策略评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令中加 `--task-dir "$task_dir"`。部署前会核对检查点和现场的模板摘要、物体顺序及点数。请保留训练时的资产，更换网格后需重新准备、采样和标注。

| 跟踪暂时缺失时 | 如何使用已有信息 |
| --- | --- |
| 离线标注 | 可沿用本段最近一次直接观测到的完整场景，时效从原相机帧起算 |
| 离线加 `--repair-gaps` | 利用同段内前后相距不超过 1 秒的有效观测尝试回补。回补使用未来帧，实验中应单独注明 |
| [在线部署](../dexmani_real/deploy/vision.py) | 只在同一帧内所有物体均有效时更新点云。上一份完整点云过期后尝试保持，等待跟踪恢复 |

离线和在线共用 `hoi_tracking` 及 `execution.hoi_max_age_s`，后者默认 0.25 秒。两处使用同一份 `--config experiment.py`。需要重算已有模板或标注时，分别在采样或标注命令上加 `--overwrite`。
