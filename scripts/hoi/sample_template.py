from pathlib import Path
import numpy as np
from dexmani_real.configs.real import HOI_NUM_POINTS
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.object_tracking import task as task_files
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require
from dexmani_real.utils.io import atomic_file

MIN_POINTS = 64

def sample_object_template(sampling, task_dir, overwrite):
    task = task_dir.expanduser().resolve()
    output = task / "hoi"
    path = output / "template.npz"
    if path.exists() and not overwrite:
        task_files.load_hoi_task(task)
        return output

    names = [obj["name"] for obj in task_files.task_objects(task)]
    max_objects = HOI_NUM_POINTS // MIN_POINTS
    require(
        len(names) <= max_objects,
        f"{HOI_NUM_POINTS} 点、每物体至少 {MIN_POINTS} 点，最多支持 {max_objects} 个物体",
    )

    from cordvip_geometry.mesh import load_mesh

    meshes = [load_mesh(task_files.tracking_mesh_path(task, name)) for name in names]

    # 每个物体重置种子，避免前一个物体的采样量影响后续候选点。
    seeds = [sampling.seed] * len(meshes)
    points_local, offsets = sample_mesh_surfaces(meshes, HOI_NUM_POINTS, seeds, sampling, minimum=MIN_POINTS)

    output.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez(stream, points_local=points_local, object_names=np.asarray(names), offsets=offsets)
    return output

if __name__ == "__main__":
    parser = ConfigParser("从物体网格采样模板")
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    cfg, opts = parser.options()
    print(sample_object_template(cfg.template_sampling, **opts))
