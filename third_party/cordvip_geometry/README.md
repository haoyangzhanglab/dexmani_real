# cordvip_geometry

`cordvip_geometry` 结合物体网格和 RGB-D 图像，跟踪多个刚体相对于相机的位姿。Grounding DINO 和 SAM 2 负责检测与分割，Cutie 跟踪物体掩码，FoundationPose++ 估计位姿。

DexMani Real 用物体位姿和相机外参，将固定的表面点模板变换到机器人基座坐标系。即使视角变化，同一编号的点仍对应物体表面的同一位置。

## 首次使用

在 DexMani Real 仓库根目录运行[安装脚本](scripts/install_perception.sh)，再用 `python -m cordvip_geometry download` 下载跟踪模型。FoundationPose 权重需单独准备。

若要从照片重建网格，用 `reconstruction` 参数再次运行安装脚本，再执行 `python -m cordvip_geometry download --models shape`。

## 准备网格与模板

在 [task.json](../../assets/pointcloud_template/object/pnp_apple_banana/task.json) 中列出物体，为每个物体建立与 `name` 同名的子目录。默认用物体名检测目标，也可用 `prompt` 指定能区分各物体的英文描述。

- **已有米制网格**时，将文件放在 `<物体名>/mesh/mesh_m.obj`。
- **从照片重建**时，提供 `<物体名>/reference.jpg`。在该物体的配置中填写缩放因子 `scale_to_meters`，或用 `size_axis` 和 `size_meters` 指定网格某一轴的实测长度。

```bash
task=assets/pointcloud_template/object/pnp_apple_banana
python scripts/hoi/prepare_task.py "$task"
```

一次准备会为每个物体生成 `mesh/mesh_tracking.obj`，再从这些网格采样 `hoi/template.npz`。示例附带参考图，首次使用也需在本地执行准备命令。已有 `mesh_m.obj` 时直接使用它，更新物体几何请替换该米制网格后重新准备。

物体顺序、跟踪网格内容和采样设置相同时复用模板。网格摘要覆盖几何、顶点颜色或纹理与 UV。使用外置材质和纹理时，需一并保留 OBJ 引用的文件。调整采样参数可传入 `--config`。更换网格或采样设置后重新执行准备命令，训练与部署共用同一套模板。

## 离线标注与导出

离线标注需要录制中包含 RGB-D 和相机外参。以下示例为 VR 示教补充物体位姿，并导出手部和物体点云。每轮的 `hoi.h5` 保存各物体的位姿和有效标记。

```bash
python scripts/hoi/annotate_episodes.py episodes/pnp_apple_banana "$task"
python scripts/export_zarr.py episodes/pnp_apple_banana --preset cordvip --output datasets/cordvip.zarr
```

导出时优先使用录制中的在线物体点云。缺少该数据流时，才用离线标注和物体模板生成点云。手部点云由实测关节角和[手部模板](../../scripts/hoi/generate_hand_template.py)生成。

只有网格、模板点序、提示词、跟踪配置、相机标定和帧时序都一致时才复用已有标注。更改提示词无需重建模板。确认需要替换旧标注后，给 `annotate_episodes.py` 加 `--overwrite` 重新标注，再导出并训练。

## 在线部署

在[策略部署或 DAgger 接管](../../scripts/README.md)命令中加上 `--task-dir "$task"`。跟踪器只在所有物体的位姿都有效时发布新点云。物体暂时丢失时，上一帧完整点云保留原时间戳。
