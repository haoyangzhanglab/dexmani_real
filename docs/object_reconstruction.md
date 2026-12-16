# 物体重建与手物交互点云

三种点云都以 xArm7 基座为坐标系，位置单位为米。**只有 `object_pointcloud` 需要物体网格和位姿跟踪。** CordViP 配对使用手部点云和物体点云，描述手与物体的相对位置。

| 观测 | 表示的表面 | 生成方式 |
| --- | --- | --- |
| `point_cloud` | 相机可见的场景，含颜色 | [RGB-D 反投影](../dexmani_real/perception/pointcloud.py)、裁剪、滤波和采样 |
| `hand_pointcloud` | XHand 各连杆 | 用实测臂手关节做正运动学，变换[手部模板](../assets/pointcloud_template/hand/) |
| `object_pointcloud` | 任务物体的网格表面 | 用 RGB-D 跟踪各物体位姿，变换任务模板 |

手部和物体模板都保留固定点序，同一索引跨帧对应同一表面点。手部默认 1024 点。若修改 `RealConfig.hand_num_points`，需用 [generate_hand_template.py](../scripts/hoi/generate_hand_template.py) 的 `--num-points` 生成相应模板。

## 物体点云的生成流程

每个任务准备一套米制网格和物体模板，离线标注和在线部署共用。模板决定物体表面的采样点，[几何后端](../third_party/cordvip_geometry/README.md)根据 RGB-D 估计物体到彩色相机的位姿。DexMani Real 再用相机外参把模板点[变换到基座系](../dexmani_real/perception/hoi.py)。下式中各点使用齐次坐标。

```text
p_base = T_base_from_color @ T_color_from_object @ p_object
```

## 准备任务资产

在 `assets/pointcloud_template/object/pick_apple/` 下创建 `task.json`。每个物体对应一个以 `name` 命名的子目录。英文描述 `prompt` 默认取 `name`，多物体场景下每条描述应能唯一定位一个目标。

```json
{
  "objects": [
    {"name": "apple", "prompt": "red apple", "size_axis": "x", "size_meters": 0.08}
  ]
}
```

- **已有 CAD**　按[网格处理说明](../third_party/cordvip_geometry/README.md#米制网格)将米制三角网格放在 `apple/mesh/mesh_m.obj`。尺寸字段可省略，提供时用于核对。
- **只有参考图**　安装[单图重建依赖](../third_party/cordvip_geometry/README.md#可选单图重建)，把照片放在 `apple/reference.jpg`，提供实测尺寸用于定标。示例沿网格 X 轴的宽度为 8 cm，按实物修改。已有米制网格时脚本优先使用网格，替换照片不会自动重建。

从仓库根目录运行，后续步骤沿用同一个 `task_dir`。

```bash
task_dir=assets/pointcloud_template/object/pick_apple
python scripts/hoi/prepare_task.py --task-dir "$task_dir"
python scripts/hoi/sample_template.py --task-dir "$task_dir"
```

[准备脚本](../scripts/hoi/prepare_task.py)为每个物体生成 `mesh/mesh_tracking.obj`。[采样脚本](../scripts/hoi/sample_template.py)在跟踪网格表面做最远点采样，按物体顺序写入 `hoi/template.npz`。所有物体合计 1024 点，每个物体至少 64 点，其余按表面积分配。

[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/)包含任务清单、参考图和模板。对应 OBJ 网格需另行准备。更换网格时重新运行准备脚本，再为采样和标注命令加 `--overwrite`。重新采样可能改变点序，请为已训练的策略保留原任务资产。

## 标注与导出

安装 [RGB-D 跟踪后端](../third_party/cordvip_geometry/README.md#rgb-d-跟踪)，确认 [Raw](data.md#raw-录制) 中有 RGB-D 和采集时的相机外参。[标注脚本](../scripts/hoi/annotate_episodes.py)将模板、逐行相机系物体位姿和有效标记写入每份 Raw 的 `hoi.h5`。

将检查命令中的 `episode_*` 替换为实际目录。先标注，再用 `--info` 检查完整场景覆盖情况。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick_apple --task-dir "$task_dir"
python scripts/visualize_episode.py episodes/pick_apple/episode_20261209_100000 --info
```

导出时将位姿和模板转换为每行 `1024 × 3` 的基座系物体点云。导出后[核对哪些 Raw 进入了训练集](data.md#核对训练集)。

```bash
python scripts/export_zarr.py episodes/pick_apple \
  --fields joint_state hand_pointcloud object_pointcloud action \
  --output datasets/pick_apple_hoi.zarr
```

### 如何判断物体标注可用

- **完整性**　`hoi.h5` 的 `object_valid` 按行、按物体记录有效性。导出 `object_pointcloud` 要求每行都有全部物体的有效位姿。例如 `完整场景 32/35` 会导致整份 Raw 被拒收。
- **短暂丢失**　[离线标注](../dexmani_real/dataprocess/annotation.py)对同一相机帧只跟踪一次。漏检时可沿用本段内最近直接观测到的完整场景。有效期从原始相机采样时刻起算，`execution.hoi_max_age_s` 默认 0.25 秒。
- **离线回补**　`--repair-gaps` 可利用同段内前后相距不超过 1 秒的有效观测尝试回补缺失位姿。**回补使用未来帧，仅适用于离线标注。** 做对照实验时记录是否启用。

## 训练 CordViP

当前 [DexMani Policy](https://github.com/haoyangzhanglab/dexmani_policy) 的 CordViP 使用关节状态、手部点云和物体点云，只支持关节动作标签 `action`。以下命令在训练环境中从 DexMani Real 根目录运行。

```bash
python -m dexmani_policy.train --config-name=cordvip \
  task_name=pick_apple zarr_path="$PWD/datasets/pick_apple_hoi.zarr" action_key=action
```

## 在线部署

在[策略评估](policy_deployment.md#启动评估)或 [DAgger](dagger.md#启动会话) 命令中加 `--task-dir "$task_dir"`。连接设备前会核对检查点和现场的模板摘要、物体顺序及点数。任一项缺失或不一致都会中止启动。

[在线跟踪](../dexmani_real/deploy/vision.py)仅在同一帧内所有任务物体的位姿都有效时更新点云。上一份完整点云过期后，策略暂停并等待跟踪恢复。

离线标注和在线部署通过 `RealConfig.hoi_tracking` 共用跟踪参数。改动参数时，两处都用 `--config experiment.py` 指定[同一实验配置](../README.md#安装与配置)，并用 `--overwrite` 重新标注。导出只读取已有标注，不会重新跟踪。
