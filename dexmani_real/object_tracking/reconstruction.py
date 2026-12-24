"""从米制 CAD 或参考图准备任务跟踪网格。"""

import gc
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import HOI_MAX_OBJECTS, HOI_MIN_POINTS_PER_OBJECT, HOI_NUM_POINTS, TemplateSamplingConfig
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.object_tracking.task import (
    METRIC_MESH_PATH,
    TRACKING_MESH_NAME,
    load_hoi_task,
    task_objects,
    tracking_mesh_path,
)
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.utils.io import atomic_file


@dataclass(frozen=True)
class ImageReconstruction:
    """同一物体的分割输入、重建参数和输出路径，供两阶段按相同顺序消费。"""

    image: Path
    prompt: str
    instance: int | None
    output: Path
    metric_mesh: Path
    scaling: dict
    parameters: dict


def prepare_tracking_mesh(mesh_path: Path, scaling: dict) -> None:
    target = mesh_path.with_name(TRACKING_MESH_NAME)
    axis = scaling.get("size_axis")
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


def _prepare_object(directory: Path, obj: dict) -> ImageReconstruction | None:
    from cordvip_geometry.mesh import validate_scale

    mesh = directory / METRIC_MESH_PATH
    existing = mesh.exists()
    scaling = {key: obj[key] for key in ("scale_to_meters", "size_axis", "size_meters") if obj.get(key) is not None}
    if not existing or scaling:
        validate_scale(**scaling)
    if existing:
        prepare_tracking_mesh(mesh, scaling)
        return None

    image = obj.get("image", "reference.jpg")
    if not isinstance(image, str) or not image:
        raise ValueError("image 必须为非空路径字符串")
    image_path = directory / image
    if not image_path.is_file():
        raise FileNotFoundError(f"{obj['name']}: 参考图不存在或不是文件：{image_path}")
    instance = obj.get("instance")
    if instance is not None and (type(instance) is not int or instance < 0):
        raise ValueError("instance 必须为非负整数")
    from cordvip_geometry.reconstruction import validate_reconstruction_parameters

    parameters = {key: obj[key] for key in ("seed", "steps", "octree_resolution", "num_chunks") if key in obj}
    validate_reconstruction_parameters(**parameters)
    return ImageReconstruction(
        image_path,
        obj["prompt"],
        instance,
        output=directory / "reconstruction",
        metric_mesh=mesh,
        scaling=scaling,
        parameters=parameters,
    )


def prepare_task(task):
    task = Path(task).expanduser().resolve()
    jobs = []
    for obj in task_objects(task):
        name = obj["name"]
        try:
            if job := _prepare_object(task / name, obj):
                jobs.append(job)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error

    if not jobs:
        print(f"已由现有米制网格准备跟踪资产：{task}")
        return

    import torch
    from cordvip_geometry.weights import DEFAULT_MODELS_DIR

    models_dir = PROJECT_DIR / DEFAULT_MODELS_DIR
    _segment_images(jobs, models_dir)
    # 分割模型已离开作用域，加载重建模型前释放显存。
    gc.collect()
    torch.cuda.empty_cache()
    _reconstruct_meshes(jobs, models_dir)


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


def _reconstruct_meshes(jobs: list[ImageReconstruction], models_dir: Path) -> None:
    from cordvip_geometry.mesh import scale_mesh
    from cordvip_geometry.reconstruction import load_shape_model, reconstruct_mesh
    from PIL import Image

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


def sample_object_template(task: str | Path, *, sampling: TemplateSamplingConfig, overwrite: bool = False) -> Path:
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
