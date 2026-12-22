# 物体重建与手物点云

CordViP 需要手部和物体点云。若只训练使用场景点云的 DP3，可直接[导出训练数据](data.md#导出训练数据)。

| 字段 | 表示什么 | 需要准备 |
| --- | --- | --- |
| `point_cloud` | 相机看到的场景表面，带颜色 | RGB-D、相机外参，默认还需要桌面标定 |
| `hand_pointcloud` | XHand 各连杆表面 | 实测关节和仓库自带的[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的模型表面，含被遮挡部分 | 物体网格、固定模板和跟踪位姿 |

三类点云都在 xArm7 基座系下表示，位置单位为米。物体点云中被遮挡的部分由模型估计，检查标注时要特别关注网格尺度和朝向。

## 准备任务资产

以 `pick_apple` 为例，在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`，并为物体建立同名子目录 `apple/`。`prompt` 使用能在画面中识别该物体的英文描述。多物体可参考 [pnp_apple_banana](../assets/pointcloud_template/object/pnp_apple_banana/task.json)。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

按已有材料选择一种方式。两者都存在时优先使用网格。

- **已有 CAD**　将[米制三角网格](../third_party/cordvip_geometry/README.md#米制网格)放在 `apple/mesh/mesh_m.obj`。可以省略尺寸字段，保留时程序会核对指定轴的长度。
- **只有照片**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，将照片放在 `apple/reference.jpg`。按实物填写尺寸，示例中网格 X 轴长度为 8 cm。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

第一步为每个物体生成 `mesh/mesh_tracking.obj`，第二步从所有物体表面合计采样 1024 个点，保存为 `hoi/template.npz`。同一实验应沿用这份模板，以保持各帧点序一致。更换网格后需重新采样、标注和导出。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认[原始录制](data.md#raw-录制)包含 RGB-D 和采集时的相机外参。已有在线物体点云时，默认导出会优先使用它，可跳过离线标注。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
```

位姿标注保存在每轮录制的 `hoi.h5` 中。用[对齐视图](data.md#检查录制)检查物体轮廓、朝向和手指接触位置。重新采样模板或覆盖已有标注时，给对应命令加 `--overwrite`。

沿用[固定留出集](data.md#固定留出集)的录制名单。将 `val` 换成实际目录名。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --include "$val" --output datasets/pick_apple_hoi_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --holdout datasets/pick_apple_hoi_holdout.zarr --output datasets/pick_apple_hoi_train.zarr
```

导出要求同一帧内所有物体都有有效位姿。短暂缺失时可沿用同一段内最近的完整场景，同时沿用原始时间与配图。无法取得有效场景时，默认剔除该行并分段。

**离线回补仅供分析。** 标注时加 `--repair-gaps` 会利用未来帧补齐缺口。此类标注需用 `--repaired-hoi` 单独导出，不能与 `--reviewed-prefix` 合用。依赖回补数据的检查点无法通过真机部署预检。

## 训练 CordViP

在 Policy 环境中运行，保留独立留出集做[开环对照](data.md#开环对照)。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/cordvip"
```

如需预训练编码器，按 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的 CordViP 配方准备接触监督。预训练和主策略训练须使用相同的录制片段与物体标注。

## 在线部署

[策略评估](policy_deployment.md#启动评估)和 [DAgger](dagger.md#启动会话) 都需要训练时使用的网格、模板、提示词和跟踪配置。预检与真机执行时均加 `--task-dir`。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/run_policy.py ../dexmani_policy/experiments/pick_apple/cordvip \
  --task-dir "$task_dir" --check --device cpu
```

跟踪结果过期时，策略请求臂手保持。重新获得完整场景后可能[自动恢复运动](policy_deployment.md#暂停与恢复)。
