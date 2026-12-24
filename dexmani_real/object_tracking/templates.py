"""从任务物体网格生成固定点序的点云模板。"""

from pathlib import Path

import numpy as np

from dexmani_real.configs.perception.pointcloud import (
    HOI_MAX_OBJECTS,
    HOI_MIN_POINTS_PER_OBJECT,
    HOI_NUM_POINTS,
    TemplateSamplingConfig,
)
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.object_tracking.task import load_hoi_task, task_objects, tracking_mesh_path
from dexmani_real.utils.io import atomic_file


def sample_object_template(task: str | Path, *, sampling: TemplateSamplingConfig, overwrite: bool = False) -> Path:
    """已有模板的点序是数据定义的一部分。更换采样配置也需显式选择重建。"""
    task = Path(task).expanduser().resolve()
    output = task / "hoi"
    path = output / "template.npz"
    if path.exists() and not overwrite:
        load_hoi_task(task)
        return output

    names = [obj["name"] for obj in task_objects(task)]
    if len(names) > HOI_MAX_OBJECTS:
        raise ValueError(
            f"{HOI_NUM_POINTS} 点、每物体至少 {HOI_MIN_POINTS_PER_OBJECT} 点，最多支持 {HOI_MAX_OBJECTS} 个物体"
        )
    from cordvip_geometry.mesh import load_mesh

    meshes = [load_mesh(tracking_mesh_path(task, name)) for name in names]
    # 每个物体都从同一个种子开始，使其候选点不受前一个物体采样量的影响。
    points, offsets = sample_mesh_surfaces(
        meshes,
        HOI_NUM_POINTS,
        minimum=HOI_MIN_POINTS_PER_OBJECT,
        seeds=[sampling.seed] * len(meshes),
        candidates_per_point=sampling.candidates_per_point,
    )
    template = {"points_local": points, "object_names": np.asarray(names), "offsets": offsets}
    output.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez(stream, **template)
    return output
