# 物体重建与手物点云

CordViP 用关节状态、手部点云和物体点云描述抓握。三类点云都在 xArm7 基座系下表示，单位为米。**只有物体点云需要任务网格和位姿跟踪。**

| 字段 | 表示的表面 | 生成方式 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，带颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆 | 用实测关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 所有任务物体，包括被遮挡的部分 | 用各物体的六自由度位姿变换固定模板 |

## 从网格到基座系点云

同一份米制网格有两个用途。Real 从网格表面采样一次，固定模板点序。[cordvip_geometry](../third_party/cordvip_geometry/README.md) 将网格与每帧 RGB-D 对齐，估计物体系到彩色相机系的位姿。

[Real 的手物点云模块](../dexmani_real/perception/hoi.py)再应用采集时的相机外参。对模板中的齐次点，变换顺序为 `p_base = T_base_from_color @ T_color_from_object @ p_object`。同一索引始终对应同一个物体表面点，点的位置精度取决于网格尺度、跟踪位姿和外参。

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体使用一个同名子目录，`prompt` 用能在场景中唯一定位物体的英文描述。多物体配置见 [pnp_apple_banana](../assets/pointcloud_template/object/pnp_apple_banana/task.json)。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有 CAD**　将[米制三角网格](../third_party/cordvip_geometry/README.md#米制网格)放到 `apple/mesh/mesh_m.obj`。可省略尺寸字段，保留时会核对指定轴的长度。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，把图片放到 `apple/reference.jpg`，按实物填写定标尺寸。示例将网格 X 轴长度定为 8 cm。已有米制网格时优先使用网格。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备网格](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样模板](../scripts/hoi/sample_template.py)按物体顺序将合计 1024 个点写入 `hoi/template.npz`。手部模板独立生成，调整手部点数时使用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py)。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 中有 RGB-D 和采集时的相机外参。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
```

[离线标注](../dexmani_real/dataprocess/annotation.py)将模板、相机系物体位姿和有效标记写入每份 Raw 的 `hoi.h5`。先[检查录制](data.md#检查与真机回放)，对照图像核对物体朝向和手指接触位置。每个入选行必须有完整场景，缺失行默认剔除并切段。

以下示例沿用基线的[固定留出集](data.md#固定留出集)，另行导出含手物点云的留出数据。`val` 应与基线使用同一份示教。

```bash
val=episode_20261209_100000
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --include "$val" --output datasets/pick_apple_hoi_holdout.zarr
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --holdout datasets/pick_apple_hoi_holdout.zarr --output datasets/pick_apple_hoi_train.zarr
```

若要与 DP3、FlowMatch 在相同控制行上比较，两次导出均可改用 `--fields joint_state action hand_pointcloud object_pointcloud point_cloud rgb camera_intrinsic camera_extrinsic`，让三个模型共用数据。不同窗口长度仍可能产生不同的[开环评估窗口](data.md#读取开环对照窗口)。

## 训练 CordViP

以下命令在 Policy 环境中从头训练主策略。留出集仅用于评估。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi_train.zarr" \
  action_key=action dataset.val_episodes=0 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/cordvip"
```

**可选的编码器预训练**　先用 `--config-name=pretrain/cordvip` 训练编码器，再给上面的主策略命令加 `initialization.encoder=/path/to/encoder.pt`。主策略始终读取原训练集。

- 保留接触损失时，先用 Policy 的 `dexmani_policy.datasets.preprocess.contact_map` 生成带接触标签的预训练副本，需要 Open3D。重算位姿后需重新生成标签并预训练。
- 关闭接触损失时，给预训练命令加 `model.contact_loss_weight=0`，直接使用原训练集。

## 在线部署

给[评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令加 `--task-dir "$task_dir"`。先用训练时的任务资产预检。

```bash
python scripts/run_policy.py ../dexmani_policy/experiments/pick_apple/cordvip \
  --task-dir "$task_dir" --check --device cpu
```

[在线跟踪](../dexmani_real/deploy/vision.py)只有在同一帧内所有物体都有效时才更新场景。短暂缺失时沿用最近的完整场景，从原相机帧计龄。`execution.hoi_max_age_s` 默认 0.25 秒，过期后策略尝试保持并等待恢复。若模型还用 RGB，[配图](data.md#选择字段)跟随物体点云的来源帧，关节仍取当前拍。

离线标注只在同一连续段内沿用完整场景。可选 `--repair-gaps` 会利用未来帧回补缺口，需用 `--repaired-hoi` 单独导出，不能与物体点云的 `--reviewed-prefix` 合用。比较在线与离线结果时应注明是否回补。

**随实验保存网格、模板、提示词和跟踪配置。** 更换网格后依次重新准备网格、采样模板、标注并导出。替换已有模板和标注时，分别给采样和标注命令加 `--overwrite`。
