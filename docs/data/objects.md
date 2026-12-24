# 物体模板与跟踪

当策略需要 `object_pointcloud` 时，为每个物体准备局部几何模板，并在每帧估计它到相机的位姿。模板点序在不同帧间保持一致。只用 `point_cloud` 的 DP3 实验可跳过本章。

## 1. 准备可选环境

使用[几何依赖](../setup.md)，并安装仓库内独立维护的 `cordvip_geometry` 包。

```bash
python -m pip install -e 'third_party/cordvip_geometry[mesh,vision,cloud]'
```

若要运行跟踪，先在兼容的 Conda 环境中准备 CUDA 编译器、头文件和 C++ 编译器。下面的[安装脚本](../../third_party/cordvip_geometry/scripts/install_perception.sh)会下载第三方源码、应用适配并编译扩展。模型下载需要网络与磁盘空间。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh
python -m cordvip_geometry download --models grounding sam cutie
```

FoundationPose 权重需另行放入 `third_party/FoundationPose-plus-plus/FoundationPose/weights/`。已有米制网格时可跳过图像重建。需要从单图重建时，在上述环境中继续安装。

```bash
bash third_party/cordvip_geometry/scripts/install_perception.sh reconstruction
python -m cordvip_geometry download --models shape
```

## 2. 把物体尺寸和名称固定下来

新建 `tasks/lift_cube/task.json`。假设方块沿网格 X 轴实测为 4 cm。

```json
{
  "objects": [
    {"name": "cube", "prompt": "red cube", "size_axis": "x", "size_meters": 0.04}
  ]
}
```

`name` 对应任务下唯一的物体目录，`prompt` 是分割提示。优先放入 `tasks/lift_cube/cube/mesh/mesh_m.obj`，顶点坐标用米。提供了实测尺寸时脚本会与网格核对。若没有网格，准备 `tasks/lift_cube/cube/reference.jpg`，脚本会尝试重建并按实测尺寸缩放。

```bash
TASK=tasks/lift_cube
python scripts/hoi/prepare_task.py "$TASK"
python scripts/hoi/sample_template.py "$TASK" --config workcell.yaml
```

第一步生成 `cube/mesh/mesh_tracking.obj`，第二步生成 `hoi/template.npz`。所有物体共 1024 点，每个物体至少 64 点。保留任务文件、网格、模板以及对象顺序，部署时用同一份 `--task-dir`。重新采样可能改变点序和模板标识。

手部模板独立于物体，默认使用随包提供的 `assets/pointcloud_template/hand/hand_1024.npz`。如需按新模型或点数生成模板，先在 `workcell.yaml` 里将 `environment.hand_template_dir` 指向独立目录，并设置 `hand_num_points`。生成后导出和部署都要使用同一份模板。

```bash
python scripts/hoi/generate_hand_template.py --config workcell.yaml
```

## 3. 标注、审看、导出

原始示教需包含 RGB-D 和相机外参。标注按相机帧处理并在每轮目录写入 `hoi.h5`。已有结果且设置相符时跳过，重新生成前保存旧结果，再显式选择 `--overwrite`。

```bash
python scripts/hoi/annotate_episodes.py episodes/lift_cube "$TASK" --config workcell.yaml
python scripts/visualize_episode.py episodes/lift_cube/episode_20260115_103000_000001 --info
python scripts/export_zarr.py episodes/lift_cube --config workcell.yaml --preset cordvip --output datasets/lift_cube_hoi.zarr
```

先查看完整场景帧数，再用[查看器](../lab/replay.md)检查物体轮廓、尺度、遮挡前后的位姿。物体点云投影到基座系时，依次应用物体到彩色相机、彩色相机到基座的变换。

## 4. 明确模型能看到什么

- **在线可用的数据**　默认导出优先读取录制的 `streams/cloud`，否则读取未做缺口修复的 `hoi.h5`。跟踪短时缺失时只能沿用有效期内的已有结果，物体点云与来源相机帧绑定。
- **使用未来帧的离线分析**　`--repair-gaps` 可能利用缺口之后的帧修复轨迹，默认修复窗口为 1 秒。导出时需显式使用 `--repaired-hoi`。把这组结果独立保存，避免用于衡量实时可用观测下的部署表现。

[任务与模板实现](../../dexmani_real/object_tracking/task.py) · [实验手册](../README.md)
