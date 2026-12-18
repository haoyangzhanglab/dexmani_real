# 物体重建与手物交互点云

CordViP 用实测关节、手部点云和物体点云描述抓握过程。**只有 `object_pointcloud` 需要任务物体网格和位姿跟踪。** 三类点云都在 xArm7 基座系下表示，位置单位为米。

| 字段 | 表示什么 | 如何生成 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景表面及颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆表面 | 由实测臂手关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 用每帧估计的物体位姿变换固定的物体模板 |

## 物体点云的生成流程

每个任务先从米制网格采样一次表面点。[cordvip_geometry](../third_party/cordvip_geometry/README.md) 逐帧估计物体系到彩色相机系的变换，[DexMani Real](../dexmani_real/perception/hoi.py) 再用相机外参将模板点变换到基座系。

```text
p_base = T_base_from_color @ T_color_from_object @ p_object
```

这样，同一个点索引在不同帧对应同一个物体表面点。离线标注和在线部署应共用跟踪网格、模板和物体顺序。手部模板也保留固定点序，修改 `hand_num_points` 时用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 生成对应模板。

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体对应一个以 `name` 命名的子目录。`prompt` 默认使用物体名，英文描述需能在场景中唯一定位该物体。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

| 已有材料 | 放置位置 | 尺寸要求 |
| --- | --- | --- |
| CAD | 将[米制三角网格](../third_party/cordvip_geometry/README.md#米制网格)放到 `apple/mesh/mesh_m.obj` | 可省略尺寸字段，保留时程序会核对尺寸 |
| 参考图 | 安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放到 `apple/reference.jpg` | 按实物修改定标尺寸，示例用网格 X 轴的 8 cm 宽度 |

两种输入同时存在时，程序优先使用米制网格。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)把所有物体的表面点写入 `hoi/template.npz`，合计 1024 点。可参考[多物体任务](../assets/pointcloud_template/object/pnp_apple_banana/)，跟踪网格需在本地准备。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 包含 RGB-D 和采集时的相机外参。沿用上面的 `task_dir`，把 `episode` 换成实际录制目录。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
```

[离线标注](../dexmani_real/dataprocess/annotation.py)将模板、相机系物体位姿和有效标记写入每份录制的 `hoi.h5`。先核对完整场景的覆盖率，再抽看物体朝向和接触位置。**导出要求每个入选行的全部物体都有效。** 若所需行存在跟踪缺口，导出器会拒收该份 Raw。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/pick_apple_hoi.zarr
```

比较 CordViP、DP3 和 FlowMatch 时，可在同一条 `--fields` 中追加 `point_cloud rgb camera_intrinsic camera_extrinsic`。三种模型从同一份 Zarr 读取各自的字段，避免因标注覆盖不同而使用不同的示教。

## 训练 CordViP

在 DexMani Policy 训练环境中运行。将 `val` 换成与[基线训练](data.md#共用数据集训练-dp3-和-flowmatch)相同的留出来源 ID，先[确认该来源已入选](data.md#核对训练集)。

```bash
val=episode_20261209_100000
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action \
  dataset.val_episodes=0 "dataset.val_source_episodes=[$val]"
```

## 在线部署

在[评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令中加 `--task-dir "$task_dir"`。部署前会核对模板摘要、物体顺序和点数。若更换网格，重新生成跟踪网格、采样模板和标注，再导出数据。重算已有模板或标注时给对应命令加 `--overwrite`。

[在线跟踪](../dexmani_real/deploy/vision.py)只用同一帧内所有物体都有效的结果更新点云。短暂丢失时可沿用最近的完整场景，时效从原始相机帧起算，默认上限为 0.25 秒。过期后策略尝试保持，等待跟踪恢复。

离线标注与部署共用 `hoi_tracking` 和 `execution.hoi_max_age_s`。离线短暂沿用只限同一连续段。可选的 `--repair-gaps` 会使用同段前后间隔不超过 1 秒的观测尝试回补。**回补使用未来帧**，在线部署无法使用，论文对照时应注明。
