import argparse
import gc
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.object_tracking import task as task_files
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils import require
from dexmani_real.utils.io import atomic_file


@dataclass(frozen=True)
class ImageReconstruction:
    image: Path
    prompt: str
    instance: int | None
    output: Path
    metric_mesh: Path
    scaling: dict
    parameters: dict


def prepare_tracking_mesh(mesh_path: Path, scaling: dict) -> None:
    target, axis = mesh_path.with_name(task_files.TRACKING_MESH_NAME), scaling.get("size_axis")
    from cordvip_geometry.mesh import MAX_MESH_FACES, load_mesh, simplify_mesh

    mesh = load_mesh(mesh_path)
    if axis is not None:
        size = scaling["size_meters"]
        if not np.isclose(mesh.extents["xyz".index(axis)], size, rtol=1e-4, atol=1e-6):
            raise ValueError(f"{mesh_path}: 米制网格的 {axis} 尺寸与实测 {size} m 不一致")
    with atomic_file(target, "wb", overwrite=True) as stream:
        if len(mesh.faces) <= MAX_MESH_FACES:
            # 原样复制，保留 OBJ 的顶点顺序和同目录材质引用。
            with mesh_path.open("rb") as source:
                shutil.copyfileobj(source, stream)
        else:
            reduced = simplify_mesh(mesh)
            # OBJ 的 17 位有效数字可往返 float64，同时保留简化后的顶点颜色与面序。
            rgb = reduced.visual.vertex_colors[:, :3] / 255.0
            vertices_rgb = np.column_stack((reduced.vertices, rgb))
            np.savetxt(stream, vertices_rgb, fmt="v %.17g %.17g %.17g %.17g %.17g %.17g")
            np.savetxt(stream, reduced.faces + 1, fmt="f %d %d %d")
    print(f"已准备跟踪网格：{target}")


def prepare_task(task: Path):
    from cordvip_geometry.mesh import validate_scale
    from cordvip_geometry.reconstruction import validate_reconstruction_parameters

    jobs = []
    for obj in task_files.task_objects(task):
        directory = task / obj["name"]
        mesh = directory / task_files.METRIC_MESH_PATH
        scaling = {k: obj[k] for k in ("scale_to_meters", "size_axis", "size_meters") if obj.get(k) is not None}
        existing = mesh.exists()
        if not existing or scaling:
            validate_scale(**scaling)
        if existing:
            prepare_tracking_mesh(mesh, scaling)
            continue
        image, instance = obj.get("image", "reference.jpg"), obj.get("instance")
        require(isinstance(image, str) and image, f"{directory}: image 必须为非空路径字符串")
        require((directory / image).is_file(), f"参考图不存在或不是文件：{directory / image}", FileNotFoundError)
        require(instance is None or type(instance) is int and instance >= 0, f"{directory}: instance 必须为非负整数")
        params = {k: obj[k] for k in ("seed", "steps", "octree_resolution", "num_chunks") if k in obj}
        validate_reconstruction_parameters(**params)
        output = directory / "reconstruction"
        jobs.append(ImageReconstruction(directory / image, obj["prompt"], instance, output, mesh, scaling, params))
    if not jobs:
        print(f"已由现有米制网格准备跟踪资产：{task}")
        return
    reconstruct(jobs)


def _segment_images(jobs: list[ImageReconstruction], models_dir: Path) -> None:
    from cordvip_geometry.segmentation import SAM2Segmenter
    from cordvip_geometry.visualization import choose, load_rgb_image, save_selection
    from cordvip_geometry.weights import resolve_sam_model

    checkpoint, config = resolve_sam_model(models_dir)
    segmenter = SAM2Segmenter(PROJECT_DIR, checkpoint, config, models_dir)
    for job in jobs:
        rgb = load_rgb_image(job.image)
        candidates = segmenter.predict(rgb, job.prompt)
        index = choose(rgb, candidates, job.instance, headless=True)
        job.output.mkdir(parents=True, exist_ok=True)
        save_selection(job.output, rgb, candidates, index)


def reconstruct(jobs: list[ImageReconstruction]):
    import torch
    from cordvip_geometry.mesh import scale_mesh
    from cordvip_geometry.reconstruction import load_shape_model, reconstruct_mesh
    from cordvip_geometry.weights import DEFAULT_MODELS_DIR
    from PIL import Image

    models_dir = PROJECT_DIR / DEFAULT_MODELS_DIR
    _segment_images(jobs, models_dir)
    # 分割模型已离开作用域，加载重建模型前释放显存。
    gc.collect()
    torch.cuda.empty_cache()
    model = load_shape_model(PROJECT_DIR, models_dir)
    for job in jobs:
        with Image.open(job.output / "foreground_rgba.png") as image:
            mesh = reconstruct_mesh(model, image, **job.parameters)
        mesh.export(job.output / "mesh_unscaled.obj")
        metric_mesh = scale_mesh(mesh, **job.scaling)
        job.metric_mesh.parent.mkdir(exist_ok=True)
        with atomic_file(job.metric_mesh, "wb", overwrite=False) as stream:
            metric_mesh.export(stream, file_type="obj")
        prepare_tracking_mesh(job.metric_mesh, job.scaling)
        print(f"已保存米制 Mesh：{job.metric_mesh}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 task.json 准备物体跟踪网格", allow_abbrev=False)
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    task = parser.parse_args().task_dir
    try:
        prepare_task(task.expanduser().resolve())
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
