# 物体重建与手物交互点云

CordViP 用实测关节、手部点云和物体点云描述抓握。**只有 `object_pointcloud` 需要任务物体网格和位姿跟踪。** 三类点云都在 xArm7 基座系下表示，位置单位为米。

| 字段 | 表示什么 | 如何生成 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景表面及颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆表面 | 用实测关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 用每帧的物体位姿变换固定的物体模板 |

## 物体点云的生成流程

每个任务从米制网格采样一次。之后只更新物体位姿，保持模板点序不变，使同一索引在不同帧对应同一个表面点。

```mermaid
flowchart LR
    Mesh["米制跟踪网格"] --> Sample["采样固定模板"]
    Mesh --> Track["逐帧估计物体位姿"]
    RGBD["RGB-D 与物体描述"] --> Track
    Sample --> Transform["应用位姿和相机外参"]
    Track --> Transform
    Transform --> Cloud["基座系物体点云"]
```

[cordvip_geometry](../third_party/cordvip_geometry/README.md) 输出物体系到彩色相机系的位姿。[DexMani Real](../dexmani_real/perception/hoi.py) 再用采集时的外参转换到基座系。对齐次坐标中的模板点，变换顺序为 `p_base = T_base_from_color @ T_color_from_object @ p_object`。

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体有独立的同名子目录。`prompt` 使用能在场景中唯一定位该物体的英文描述。多物体任务可参考 [pnp_apple_banana](../assets/pointcloud_template/object/pnp_apple_banana/)。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有 CAD** 时，把[米制三角网格](../third_party/cordvip_geometry/README.md#米制网格)放到 `apple/mesh/mesh_m.obj`。可以省略尺寸字段，保留时会核对指定轴的长度。
- **只有参考图** 时，安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，把图片放到 `apple/reference.jpg`。按实物修改定标尺寸，示例的网格 X 轴长度为 8 cm。已有米制网格时程序优先使用网格。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备网格](../scripts/hoi/prepare_task.py)生成各物体的 `mesh/mesh_tracking.obj`。[采样模板](../scripts/hoi/sample_template.py)将所有物体合计 1024 个点写入 `hoi/template.npz`。手部模板独立生成，改变 `hand_num_points` 时使用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py)。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 含 RGB-D 和采集时的相机外参。以下命令沿用上面的 `task_dir`，将 `episode` 换成实际录制目录。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

[离线标注](../dexmani_real/dataprocess/annotation.py)把模板、相机系物体位姿和有效标记写入每份 Raw 的 `hoi.h5`。检查完整场景覆盖率，再对照图像查看物体朝向和接触位置。**每个入选行的所有物体都须有效。** 若仍有缺口，导出器会拒收该份 Raw。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --output datasets/pick_apple_hoi.zarr
```

比较 CordViP、DP3 和 FlowMatch 时，可将预设替换为 `--fields joint_state action hand_pointcloud object_pointcloud point_cloud rgb camera_intrinsic camera_extrinsic`。三种模型从同一份 Zarr 选择输入，避免跟踪缺口造成样本差异。

## 训练 CordViP

在 DexMani Policy 环境中从 Real 仓库根目录运行。下例从至少两份入选 Raw 中留出一份。与[基线](data.md#共用数据集训练-dp3-和-flowmatch)比较时，核对各实验的 `validation_episodes`。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action \
  dataset.seed=42 dataset.val_episodes=1
```

## 在线部署

给[评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令加 `--task-dir "$task_dir"`。离线标注和部署共用跟踪网格、模板和物体顺序。更换网格后重新准备网格、采样模板、标注并导出。重算已有模板和标注时，分别给采样与标注命令加 `--overwrite`。

[在线跟踪](../dexmani_real/deploy/vision.py)仅在同一帧内所有物体都有效时更新点云。短暂丢失时可沿用最近的完整场景，时效按原相机帧计算，`execution.hoi_max_age_s` 默认 0.25 秒。过期后策略尝试保持，等待跟踪恢复。

离线标注也只在同一连续段内沿用完整场景。可选的 `--repair-gaps` 会利用缺口前后的观测尝试回补。**回补使用未来帧**，在线部署无法使用，比较实验时应记录是否开启。
