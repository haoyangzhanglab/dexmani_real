[DexMani Real](../README.md) / 06

# 准备模板与跟踪物体

如果想知道手指离方块有多远，就需要把手和方块都放在同一个坐标系下，并且知道两者分别对应什么时刻。这里用固定模板表示几何，用实测关节或跟踪位姿更新模板的位置。手物交互在代码中简称 HOI。

## 先判断是否需要物体跟踪

| 想保留的信息 | 训练字段 | 如何得到 |
| --- | --- | --- |
| 相机看得见的场景表面和颜色 | `point_cloud` | 原生深度投影到基座系，结合校正后的 RGB，过滤、裁剪并采样 |
| 整只手的几何形状，包括被遮挡的部分 | `hand_pointcloud` | 对齐后的实测关节驱动各连杆模板 |
| 按物体身份排列的表面点 | `object_pointcloud` | 用每个物体的位姿变换固定的局部模板 |

只做场景云实验时，直接用 `--preset dp3` 即可。开启去桌面时，导出使用 Raw 中保存的桌面平面。[场景处理](../dexmani_real/observations/point_cloud.py)先过滤原生深度、剔除桌面和范围外的点，再做体素降采样与邻域过滤。点太多时按最远点采样，非空但不足时重复采样，空场景不能形成有效观测。

场景云和物体云使用不同的图像选择规则，不能在同一份导出中同时请求。要给物体云配图，用 `--fields joint_state hand_pointcloud object_pointcloud rgb action`。

## 准备一份方块任务

物体资产与录制分开保存，方便多轮采集共用同一模板。以下例子使用边长 4 cm 的方块和已有的米制 OBJ。目录相对启动命令的工作目录解析。

```text
task_assets/pick/
├── task.json
├── block/
│   └── mesh/
│       ├── mesh_m.obj          你提供的米制网格
│       └── mesh_tracking.obj   准备脚本生成
└── hoi/
    └── template.npz           采样脚本生成
```

在 `task.json` 中写入以下内容。

```json
{
  "objects": [
    {"name": "block", "prompt": "wooden block", "size_axis": "x", "size_meters": 0.04}
  ]
}
```

`name` 必须在任务内唯一，并对应同名目录。省略 `prompt` 时使用名称。已有 `mesh_m.obj` 时，脚本会优先采用它，用给定尺寸核对网格沿 x 轴的实际跨度。输入网格已经采用米制，脚本不会替现有 CAD 猜测单位。

只有参考图时，改放 `block/reference.jpg`，也可用 `image` 指定物体目录下的图片。保留 `size_axis` 与 `size_meters`，或单独给出 `scale_to_meters`，两种定标方式只能选一种。[图像重建流程](../dexmani_real/object_tracking/reconstruction.py)先分割目标，再生成网格并按给定尺度缩放。检查 `block/reconstruction/foreground_rgba.png` 的选区与生成网格的实测尺寸。

## 生成并固定点序

以下命令适用于已有米制 CAD 的情况。第一条安装网格处理依赖。准备脚本会写入或更新 `mesh_tracking.obj`，运行前确认任务路径。图像重建和时序跟踪另需相应模型环境。

```bash
python -m pip install -e 'third_party/cordvip_geometry[mesh]'
export TASK_DIR=task_assets/pick
python scripts/hoi/prepare_task.py --task-dir "$TASK_DIR"
python scripts/hoi/sample_template.py --task-dir "$TASK_DIR"
```

[物体采样](../dexmani_real/object_tracking/templates.py)按网格表面积分配总共 1,024 点，每个物体至少 64 点。模板保存 `object_names`、`offsets` 和 `points_local`。加载时以模板中的物体顺序为准。修改任务表的排列不会自动重排已有模板。

手部默认使用随包的 `hand_1024.npz`。要比较新的采样配置，可以生成到独立目录。

```bash
python scripts/hoi/generate_hand_template.py --output-dir generated_hand
```

要使用新模板，导出与部署都应设置 `environment.hand_template_dir: generated_hand` 和对应的 `hand_num_points`。路径相对于工作目录。重建同名模板需显式使用 `--overwrite`。即使点数完全相同，点序和内容也可能改变，应保留训练时使用的文件。

## 给已录制的 RGB-D 帧标注位姿

跟踪要求 Raw 含彩色帧、原生深度和相机外参。还需准备 GPU 后端与权重。可从[环境安装脚本](../third_party/cordvip_geometry/scripts/install_perception.sh)核对本机需要的组件。[资源检查](../third_party/cordvip_geometry/src/cordvip_geometry/tracking.py)会核对 Grounding、SAM、Cutie 和 FoundationPose 的必要文件。只有走参考图重建路径才需要加载 Hunyuan3D 形状模型。

先用一轮检查跟踪效果，再处理任务目录。沿用前文的 `TASK_DIR`，把 `EPISODE` 指向已发布的录制。

```bash
export EPISODE=episodes/pick/episode_0001
python scripts/hoi/annotate_episodes.py "$EPISODE" --task-dir "$TASK_DIR" --print-config
python scripts/hoi/annotate_episodes.py "$EPISODE" --task-dir "$TASK_DIR"
python scripts/visualize_episode.py "$EPISODE" --info
```

第一条 Python 命令只显示配置。第二条会在该轮写入 `hoi.h5`。核对摘要中的物体名与完整场景帧数，再用 `--aligned` 观察接触、遮挡和抬起时的配准。已有标注与模板和跟踪设置匹配时可复用。替换已有标注要显式传入 `--overwrite`。

```bash
python scripts/hoi/annotate_episodes.py episodes/pick --task-dir "$TASK_DIR"
python scripts/export_zarr.py episodes/pick --preset cordvip --output datasets/pick_hoi.zarr
```

## 处理遮挡与缺帧

同一个局部点变换到基座系时，按以下顺序应用位姿。

```text
物体局部点 → 该帧物体在彩色相机中的位姿 → 录制时的相机外参 → 基座系点
```

[标注文件](../dexmani_real/datasets/raw/hoi_annotations.py)保存每个物体的 `object_pose_camera`、`object_valid`、模板、相机标定和时间表。所有物体都有有效位姿，才得到一帧完整场景。物体暂时被手遮住时，要区分以下三类数据。

- **在线发布。** [跟踪进程](../dexmani_real/object_tracking/online.py)只发布完整场景，保留原相机时间与序号。读端根据 `execution.hoi_max_age_s` 判断是否仍然可用。录制包含 `streams/cloud` 时，普通导出优先使用实际发布的物体云。
- **离线短时保持。** [标注算法](../dexmani_real/object_tracking/annotation.py)可在同段内沿用最近的完整场景。此时关节对齐和 RGB 配图都要追溯到原来的相机帧。不能把旧物体位姿配给最新图像。
- **离线回补。** `--repair-gaps` 可利用缺口之后的观测在同段内回溯，跨度受 `hoi_repair_window_s` 限制。用 `--repaired-hoi` 单独导出，不能与 `--reviewed-prefix` 混用。建议把这批标注保存在独立的录制副本中，避免覆盖用于在线对照的结果。

## 与部署对照

给使用物体点云的策略预检时，传入同一任务资产目录与可信检查点。

```bash
python scripts/run_policy.py "$POLICY" --task-dir "$TASK_DIR" --check
```

若场景整体偏移，先核对相机序列号和外参方向。只有一个物体偏移时，检查该物体的网格原点、尺寸与位姿。静止时对齐、快速运动时错位，则对照相机来源序号、短时保持记录与控制拍的可见范围。优先保留原始时间信息，才能区分几何误差和时间误差。

返回 · [实验入口](../README.md) · [策略运行与接管](rollout.md)
