# 物体重建与 HOI

手物交互（HOI）用机械臂基座坐标系下的手部和物体点云表示。手部点云由实测臂手关节和 XHand 连杆模板生成。物体点云由 RGB-D 跟踪到的物体位姿、相机外参和物体表面模板生成。

## 实验流程

1. **准备任务资产。** 使用已有 CAD 或从参考图重建物体网格，按实测尺寸定标到米，再采样固定点序的表面模板。[感知后端与依赖](../third_party/cordvip_geometry/README.md)
2. **标注示教。** 选择已记录 RGB-D 和相机外参的 Raw。标注按原始行对齐，结果写入每条录制的 `hoi.h5`，供导出物体点云时使用。[实验数据](data.md)
3. **在线部署。** 需要物体点云的策略通过 `--task-dir` 使用与标注时相同的任务资产，保持点序和坐标系一致。[策略部署](policy_deployment.md)

任务目录中的 `task.json` 列出物体。更新某个物体的 `<物体名>/mesh/mesh_m.obj` 后，运行 `python scripts/cordvip/prepare_task.py --task-dir TASK` 生成同目录的 `mesh_tracking.obj`。再用 `python scripts/cordvip/sample_template.py --task-dir TASK --overwrite` 为新实验采样 `hoi/template.npz`。一个任务的所有物体合计 1024 点。重采样可能改变点序，已有训练和部署应继续使用原任务模板。只导出手部点云时，使用实测臂手关节与手部模板即可。

苹果和香蕉任务的模板准备好后，可用以下命令标注该任务的示教。

```bash
python scripts/cordvip/annotate_episodes.py episodes/pnp_apple_banana \
  --task-dir assets/pointcloud_template/object/pnp_apple_banana
```

`--repair-gaps` 可尝试修补同一连续段内的短缺口，要求同一物体的两侧观测都有效且新鲜，采样时间相隔不超过 1 秒。重新标注单条录制时，将输入指向该 episode，用 `--overwrite` 替换已有标注。
