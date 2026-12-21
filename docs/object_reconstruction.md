# 物体重建与手物点云

使用 CordViP 等需要物体点云的策略时，先为任务准备物体网格和固定模板，再标注录制中的物体位姿。只使用场景点云的策略可以直接[导出训练数据](data.md#导出训练数据)。

## 三类点云

三类点云均用 xArm7 基座系表示，位置单位为米。

| 字段 | 表示的表面 | 生成方式 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，带颜色 | 从 [RGB-D](../dexmani_real/perception/pointcloud.py) 反投影、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆 | 根据实测关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的模型表面，包括被遮挡部分 | 根据各物体的跟踪位姿变换固定模板 |

[跟踪后端](../third_party/cordvip_geometry/README.md)将网格与 RGB-D 对齐，估计物体在彩色相机系中的位姿。[手物点云模块](../dexmani_real/perception/hoi.py)再根据相机外参将模板变换到基座系。固定模板使同一索引在不同帧中对应同一物体表面点。被遮挡部分的位置取决于网格尺度和位姿估计。

## 准备任务资产

以 `pick_apple` 为例，在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体使用一个同名子目录，`prompt` 用能唯一定位该物体的英文描述。多物体配置见 [pnp_apple_banana](../assets/pointcloud_template/object/pnp_apple_banana/task.json)。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有 CAD**　将[米制三角网格](../third_party/cordvip_geometry/README.md#米制网格)放在 `apple/mesh/mesh_m.obj`。可省略尺寸字段，保留时程序会核对指定轴的长度。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，把图片放在 `apple/reference.jpg`，按实物填写定标尺寸。示例将网格 X 轴长度设为 8 cm。若已有米制网格，程序优先使用网格。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

第一步为各物体生成 `mesh/mesh_tracking.obj`，第二步从所有跟踪网格合计采样 1024 个点，写入 `hoi/template.npz`。请随实验保存网格、模板、提示词和跟踪配置。更换网格后需要重新采样、标注并导出。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 含原生 RGB-D 和采集时的外参。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
```

[离线标注](../dexmani_real/dataprocess/annotation.py)将模板、相机系物体位姿和有效标记写入每份录制的 `hoi.h5`。先[检查录制](data.md#检查与真机回放)，对照画面核对尺度、朝向和手指接触位置。采样和标注命令都需显式加 `--overwrite` 才会替换已有结果。

导出时每行都需要所有任务物体的有效位姿。缺失行默认剔除并切段。下面沿用[固定留出集](data.md#固定留出集)的录制名单，分别导出 CordViP 的留出集和训练集。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --include "$val" --output datasets/pick_apple_hoi_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --holdout datasets/pick_apple_hoi_holdout.zarr --output datasets/pick_apple_hoi_train.zarr
```

如果策略同时使用物体点云和 RGB，可用 `--fields joint_state object_pointcloud rgb action`。此时 RGB 跟随物体跟踪的来源帧。若同时导出 `point_cloud`，RGB 则跟随场景点云，不能直接用于要求物体跟踪配图的模型。

## 训练 CordViP

使用 Policy 环境训练，保留独立留出集做[开环对照](data.md#开环对照)。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/cordvip"
```

若选择预训练编码器，按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的 CordViP 配方准备接触监督，并确保预训练与主策略使用相同的训练来源、原始行区间和物体标注。

## 在线部署

[评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 时，预检和执行均用 `--task-dir` 指定训练时的任务资产。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/run_policy.py ../dexmani_policy/experiments/pick_apple/cordvip \
  --task-dir "$task_dir" --check --device cpu
```

[在线跟踪](../dexmani_real/deploy/vision.py)在同一帧内所有物体都有效时才更新场景。短暂缺失时沿用最近的完整场景，时效从原相机帧算起。超过时限后，策略尝试保持并等待恢复。

离线标注只在同一连续段内沿用完整场景。`--repair-gaps` 会利用未来帧回补短缺口，在线执行时无法获得这些信息。回补数据需用 `--repaired-hoi` 单独导出，不能与物体点云的 `--reviewed-prefix` 合用。
