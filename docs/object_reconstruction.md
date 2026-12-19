# 物体重建与手物交互点云

CordViP 用关节状态、手部点云和物体点云描述抓握。**只有 `object_pointcloud` 需要任务物体网格与位姿跟踪。** 三类点云都在 xArm7 基座系下表示，位置单位为米。

| 字段 | 表示什么 | 如何生成 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景表面和颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪和采样 |
| `hand_pointcloud` | XHand 各连杆表面 | 用实测关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 用各物体的六自由度位姿变换固定物体模板 |

## 物体点云的生成流程

每个任务只采样一次物体模板。随后每帧更新位姿，保持模板点序不变，使同一索引始终对应同一个物体表面点。物体部分被遮挡时，点云仍表示模板表面，因此质量取决于网格尺度和位姿估计。

```mermaid
flowchart LR
    Mesh["米制跟踪网格"] --> Template["固定模板"]
    Mesh --> Track["逐帧估计物体位姿"]
    RGBD["RGB-D 与物体描述"] --> Track
    Template --> Transform["应用物体位姿和相机外参"]
    Track --> Transform
    Transform --> Cloud["基座系物体点云"]
```

[cordvip_geometry](../third_party/cordvip_geometry/README.md) 估计物体系到彩色相机系的变换。[DexMani Real](../dexmani_real/perception/hoi.py) 再把模板点变换到基座系。对齐次坐标中的点，变换顺序为 `p_base = T_base_from_color @ T_color_from_object @ p_object`。

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体使用一个同名子目录。`prompt` 填写能在场景中唯一定位该物体的英文描述。多物体示例见 [pnp_apple_banana](../assets/pointcloud_template/object/pnp_apple_banana/)。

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

[准备网格](../scripts/hoi/prepare_task.py)生成每个物体的 `mesh/mesh_tracking.obj`。[采样模板](../scripts/hoi/sample_template.py)按物体顺序将合计 1024 个点写入 `hoi/template.npz`。手部模板独立生成，改变 `hand_num_points` 时使用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py)。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 中有 RGB-D 和采集时的相机外参。沿用上面的 `task_dir`，将 `episode` 换成实际录制目录。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
episode=episodes/pick_apple/episode_20261209_100000
python scripts/visualize_episode.py "$episode" --info
python scripts/visualize_episode.py "$episode" --max-frames 60
```

[离线标注](../dexmani_real/dataprocess/annotation.py)在每份 Raw 的 `hoi.h5` 中保存模板、相机系物体位姿与有效标记。先看完整场景覆盖率，再对照图像检查物体朝向和接触位置。

```bash
python scripts/export_zarr.py episodes/pick_apple --preset cordvip \
  --output datasets/pick_apple_hoi.zarr
```

每个入选行都要有完整场景。仍有缺口时，默认拒收该份 Raw。复核后可用 [`--split-missing`](data.md#选择动作监督) 删除缺失行并切段。若要与 DP3、FlowMatch 在相同行上比较，可用 `--fields joint_state action hand_pointcloud object_pointcloud point_cloud rgb camera_intrinsic camera_extrinsic` 一次导出三种模型所需的输入。

## 训练 CordViP

在 DexMani Policy 环境中从 Real 仓库根目录运行。下例从至少两份入选 Raw 中留出一份。与[基线](data.md#共用数据集训练-dp3-和-flowmatch)比较时，核对各实验的 `validation_episodes`。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action \
  dataset.seed=42 dataset.val_episodes=1 \
  hydra.run.dir="$PWD/../dexmani_policy/experiments/pick_apple/cordvip"
```

## 在线部署

给[评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令加 `--task-dir "$task_dir"`。先用同一份任务资产离线预检。

```bash
python scripts/run_policy.py ../dexmani_policy/experiments/pick_apple/cordvip \
  --task-dir "$task_dir" --check --device cpu
```

| 场景 | 如何处理跟踪缺失 |
| --- | --- |
| [在线跟踪](../dexmani_real/deploy/vision.py) | 同一帧内全部物体有效才更新点云。短时沿用最近一次完整场景，按原相机帧计龄。`execution.hoi_max_age_s` 默认 0.25 秒，过期后策略尝试保持并等待恢复 |
| 离线标注 | 只在同一连续段内沿用完整场景。可选 `--repair-gaps` 使用缺口前后的观测回补位姿，涉及未来帧，比较实验时需注明 |

若模型还用 RGB，按[配图规则](data.md#选择字段)导出。短时保持时，图像跟随物体点云的原始锚点，关节和动作仍取当前行。

**随实验保存网格、模板、提示词和跟踪配置。** 预检能核对物体顺序与总点数，无法据此判断表面点是否相同。更换网格后重新准备网格、采样模板、标注并导出。重算已有模板和标注时，分别给采样和标注命令加 `--overwrite`。
