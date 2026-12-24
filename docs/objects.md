# 从物体几何到固定点序观测

[返回首页](../README.md) · [训练集制作](export.md) · [策略预检](deployment.md)

当模型只读 `point_cloud` 时，可以跳过本章。它每帧从可见场景采样。`object_pointcloud` 则把一组固定的局部表面点随物体位姿移到基座系，遮挡区域也可能有点。`hand_pointcloud` 用实测关节和正运动学移动各连杆上的固定点。

## 1. 定义一个物体任务

在仓库根目录下创建 `tasks/move_block/task.json`。以下示例假定红色方块沿物体局部 X 轴的实际尺寸为 6 cm。

```json
{
  "objects": [
    {"name": "block", "prompt": "red block", "size_axis": "x", "size_meters": 0.06}
  ]
}
```

每个 `name` 对应一个同名子目录，名字不能重复。`prompt` 用作分割提示，省略时使用名称。每个物体可单独选择以下一种输入。

| 已有材料 | 在任务目录内放置 | 程序如何解释尺度 |
| --- | --- | --- |
| 米制 CAD | `block/mesh/mesh_m.obj` | 优先使用。可以省略尺度，填写实测轴长时会检查尺寸，已有 OBJ 不会自动缩放 |
| 参考图 | `block/reference.jpg`，或用 `image` 指定物体目录下的路径 | 重建后按 `size_axis` 和 `size_meters` 缩放，或单独提供正数 `scale_to_meters` |

如果图片中检出多个候选，在对象条目里填写从 0 开始的 `instance`。先核对选中的前景、物体坐标轴和实物尺寸，再使用重建结果。仓库的[多物体示例](../assets/pointcloud_template/object/pnp_apple_banana/task.json)包含参考图和模板。新检出代码后仍需准备对应的米制网格与跟踪网格。

## 2. 按阶段准备依赖

已有 CAD 时，安装[基础包和本地几何包](environment.md)即可准备和采样网格。涉及图像重建、标注或实时跟踪时，还需要感知后端与权重。

以下安装命令会下载源码、安装依赖并编译 CUDA 扩展。使用已激活的兼容 Conda 环境，先确认已有 Torch、TorchVision、NumPy、Transformers、C++ 编译器、环境内的 `nvcc` 和 CUDA 头文件。安装细节见[安装脚本](../third_party/cordvip_geometry/scripts/install_perception.sh)。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download --models grounding sam cutie
```

跟踪还需单独准备 FoundationPose 权重。将 `2023-10-28-18-33-37` 和 `2024-01-11-20-02-45` 两个目录放在 `third_party/FoundationPose-plus-plus/FoundationPose/weights/` 下，每个目录需有 `config.yml` 和 `model_best.pth`。分割和 Cutie 默认从 `third_party/weights/` 读取。[资源检查清单](../third_party/cordvip_geometry/src/cordvip_geometry/tracking.py)

仅从参考图生成网格时，还要在上述环境中安装 Hunyuan3D 并准备形状模型。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

## 3. 生成并冻结模板

```bash
TASK=tasks/move_block
python scripts/hoi/prepare_task.py --task-dir "$TASK"
python scripts/hoi/sample_template.py --task-dir "$TASK"
```

第一步会更新每个物体的 `mesh/mesh_tracking.obj`。缺少 `mesh_m.obj` 时才启动图片分割和形状重建，中间结果在物体目录的 `reconstruction/`。第二步写入 `hoi/template.npz`，其中 `object_names`、`offsets`、`points_local` 共同确定点的归属与顺序。全部物体共享 1024 点，每个至少 64 点，最多 16 个物体。

已有物体模板默认检查后复用。更换网格或重新采样时，先保留原任务目录，再对新任务使用 `sample_template.py --overwrite`。后续加载按模板顺序排列网格和提示。即使点数相同，换模板也可能破坏旧模型使用的点序。

通常可直接使用[随包手部模板](../assets/pointcloud_template/hand/)。若要从右手 URDF 重新采样，建议单独输出。

```bash
python scripts/hoi/generate_hand_template.py --num-points 1024 --output-dir tasks/hand
```

将 `environment.hand_template_dir` 设为 `tasks/hand`，`hand_num_points` 设为 1024，导出与部署传同一份配置。已有同名文件需要显式 `--overwrite` 才会替换。

## 4. 给录制增加物体位姿

选择含同步 RGB-D、完整相机标定和外参的 Raw。标注命令接受单条录制或其上级目录。下面沿用前面的 `TASK`。

```bash
python scripts/hoi/annotate_episodes.py episodes/move_block --task-dir "$TASK" --config workcell.yaml
python scripts/export_zarr.py episodes/move_block --config workcell.yaml \
  --preset cordvip --output datasets/move_block_objects.zarr
```

标注逐条写入 `hoi.h5`，保存每帧每个物体的 `object_pose_camera`、`object_valid`、模板、相机信息与跟踪配置。检查报告里的完整场景帧数，再用[录制查看器](recordings.md)检查遮挡前后有没有姿态翻转、对象错配。已有结果与模板和设置一致时跳过，重算需加 `--overwrite`。

### 短时保持与离线回补

- 在同一连续段中，缺少完整位姿时可短时沿用此前的完整场景。有效期从原相机帧计，`execution.hoi_max_age_s` 默认 0.25 秒。
- `annotate_episodes.py --repair-gaps` 还会利用缺口两端的观测尝试修复，`hoi_repair_window_s` 默认限制跨度为 1 秒。回补可用到未来信息。此类标注要用 `export_zarr.py --preset cordvip --repaired-hoi` 单独导出，不能和 `--reviewed-prefix` 合用。
- 常规导出优先读 Raw 已录制的 `streams/cloud`，没有时才读 `hoi.h5`。`--repaired-hoi` 明确选择修复版标注。若要同时保留两版，请在不同录制副本上分别标注。

## 5. 验证在线可用性

```bash
POLICY=checkpoints/move_block_objects.pt
python scripts/run_policy.py "$POLICY" --config workcell.yaml --task-dir "$TASK" --check
```

预检会对照对象顺序、模板标识、跟踪配置和观测时效。在线处理不使用未来帧，要求修复版物体观测的检查点会因配置不匹配而被拒绝。启动新一轮时，跟踪器等待本轮请求之后的新同步帧。只有所有物体都有可用位姿时，才发布完整场景。`execution.hoi_start_timeout_s` 默认 120 秒。

[网格准备](../dexmani_real/object_tracking/reconstruction.py) · [任务加载](../dexmani_real/object_tracking/task.py) · [离线跟踪](../dexmani_real/object_tracking/annotation.py) · [在线发布](../dexmani_real/object_tracking/online.py) · [导出取值](../dexmani_real/datasets/training/export.py)
