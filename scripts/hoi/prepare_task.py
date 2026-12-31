import gc
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import HOI_NUM_POINTS, TemplateSamplingConfig
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.object_tracking import task as task_files
from dexmani_real.observations.object_template import validate_task_template
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require
from dexmani_real.utils.io import atomic_file

MIN_POINTS = 64

@dataclass(frozen=True)
class ImageReconstruction:
    image: Path
    prompt: str
    instance: int | None
    output: Path
    metric_mesh: Path
    scaling: dict
    parameters: dict

def prepare_task(task_dir: Path, sampling: TemplateSamplingConfig) -> Path:
    # 只在实际准备任务时加载可选的几何工具，配置预览无需安装。
    from cordvip_geometry import mesh, reconstruction

    task = task_dir.expanduser().resolve()
    objects = task_files.task_objects(task)
    max_objects = HOI_NUM_POINTS // MIN_POINTS
    require(
        len(objects) <= max_objects,
        f"{HOI_NUM_POINTS} 点、每物体至少 {MIN_POINTS} 点，最多支持 {max_objects} 个物体",
    )

    jobs = []
    for obj in objects:
        directory = task / obj["name"]
        metric_path = directory / task_files.METRIC_MESH_PATH
        # 训练和部署直接依赖跟踪网格。重复准备时不再重建或简化它。
        if metric_path.with_name(task_files.TRACKING_MESH_NAME).is_file():
            continue
        has_mesh = metric_path.exists()
        scaling = mesh.scale_parameters(obj, required=not has_mesh)

        if has_mesh:
            prepare_tracking_mesh(metric_path, scaling)
            continue

        reference, instance = _reference_image(directory, obj)
        job = ImageReconstruction(
            image=reference,
            prompt=obj["prompt"],
            instance=instance,
            output=directory / "reconstruction",
            metric_mesh=metric_path,
            scaling=scaling,
            parameters=reconstruction.reconstruction_parameters(obj),
        )
        jobs.append(job)

    if jobs:
        reconstruct(jobs)
    return prepare_template(task, [obj["name"] for obj in objects], sampling)

def _reference_image(directory: Path, obj: dict) -> tuple[Path, int | None]:
    image_name = obj.get("image", "reference.jpg")
    instance = obj.get("instance")
    require(isinstance(image_name, str) and image_name, f"{directory}: image 必须为非空路径字符串")

    reference = directory / image_name
    require(reference.is_file(), f"参考图不存在或不是文件：{reference}", FileNotFoundError)
    require(
        instance is None or (type(instance) is int and instance >= 0),
        f"{directory}: instance 必须为非负整数",
    )
    return reference, instance

def prepare_tracking_mesh(mesh_path: Path, scaling: dict) -> None:
    from cordvip_geometry import mesh

    tracking_path = mesh_path.with_name(task_files.TRACKING_MESH_NAME)
    axis = scaling.get("size_axis")
    metric_mesh = mesh.load_mesh(mesh_path)
    if axis is not None:
        size_m = scaling["size_meters"]
        extent_m = metric_mesh.extents["xyz".index(axis)]
        if not np.isclose(extent_m, size_m, rtol=1e-4, atol=1e-6):
            raise ValueError(f"{mesh_path}: 米制网格的 {axis} 尺寸与实测 {size_m} m 不一致")

    reduced = mesh.simplify_mesh(metric_mesh)
    if reduced is metric_mesh:
        # 原样复制可保留 OBJ 顶点顺序和同目录材质引用。
        content = mesh_path.read_bytes()
    else:
        buffer = BytesIO()
        rgb = reduced.visual.vertex_colors[:, :3] / 255.0
        vertices_rgb = np.column_stack((reduced.vertices, rgb))

        # 17 位有效数字保证 float64 坐标可往返读取。
        np.savetxt(buffer, vertices_rgb, fmt="v %.17g %.17g %.17g %.17g %.17g %.17g")
        np.savetxt(buffer, reduced.faces + 1, fmt="f %d %d %d")
        content = buffer.getvalue()

    with atomic_file(tracking_path, "wb", overwrite=False) as stream:
        stream.write(content)
    print(f"已准备跟踪网格：{tracking_path}")

def prepare_template(task: Path, names: list[str], sampling: TemplateSamplingConfig) -> Path:
    import trimesh
    from cordvip_geometry import load_mesh

    path = task / "hoi/template.npz"
    meshes = [load_mesh(task_files.tracking_mesh_path(task, name)) for name in names]

    sampling_info: dict[str, np.ndarray | int] = {
        "object_names": np.asarray(names),
        "mesh_sha256": np.asarray([task_files.mesh_sha256(mesh) for mesh in meshes]),
        "seed": sampling.seed,
        "candidates_per_point": sampling.candidates_per_point,
        "num_points": HOI_NUM_POINTS,
        "min_points": MIN_POINTS,
    }

    # 固定点序是模型输入的一部分，相同种子也不能保证跨采样器复现。
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            for key, value in sampling_info.items():
                require(
                    key in saved and np.array_equal(saved[key], value),
                    f"{path} 的 {key} 不匹配，请在新任务目录准备模板",
                )
            validate_task_template(saved)
        return path

    # 每个物体重置种子，避免前一个物体的采样量影响后续候选点。
    seeds = [sampling.seed] * len(meshes)
    points, offsets = sample_mesh_surfaces(
        meshes, HOI_NUM_POINTS, seeds,
        candidates_per_point=sampling.candidates_per_point,
        minimum=MIN_POINTS,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=False) as stream:
        np.savez(
            stream, points_local=points, offsets=offsets,
            sampler=f"trimesh@{trimesh.__version__}:sample_surface", **sampling_info,
        )
    return path

def _segment_images(jobs: list[ImageReconstruction], models_dir: Path) -> None:
    from cordvip_geometry import segmentation, visualization, weights

    checkpoint, config = weights.resolve_sam_model(models_dir)
    segmenter = segmentation.SAM2Segmenter(PROJECT_DIR, checkpoint, config, models_dir)
    for job in jobs:
        rgb = visualization.load_rgb_image(job.image)
        candidates = segmenter.predict(rgb, job.prompt)
        index = visualization.choose(rgb, candidates, job.instance, headless=True)

        job.output.mkdir(parents=True, exist_ok=True)
        visualization.save_selection(job.output, rgb, candidates, index)

def reconstruct(jobs: list[ImageReconstruction]) -> None:
    # 已有米制网格的任务无需加载 Torch 和重建模型。
    import torch
    from cordvip_geometry import mesh, reconstruction, weights
    from PIL import Image

    models_dir = PROJECT_DIR / weights.DEFAULT_MODELS_DIR
    _segment_images(jobs, models_dir)

    # 分割器已离开作用域，在加载重建模型前释放显存。
    gc.collect()
    torch.cuda.empty_cache()

    model = reconstruction.load_shape_model(PROJECT_DIR, models_dir)
    for job in jobs:
        with Image.open(job.output / "foreground_rgba.png") as image:
            raw_mesh = reconstruction.reconstruct_mesh(model, image, **job.parameters)

        metric_mesh = mesh.scale_mesh(raw_mesh, **job.scaling)
        job.metric_mesh.parent.mkdir(exist_ok=True)
        with atomic_file(job.metric_mesh, "wb", overwrite=False) as stream:
            metric_mesh.export(stream, file_type="obj")
        prepare_tracking_mesh(job.metric_mesh, job.scaling)

if __name__ == "__main__":
    parser = ConfigParser("从 task.json 准备物体跟踪网格与点云模板")
    parser.add_argument("task_dir", type=Path, help="含 task.json 的任务目录")
    runtime, options = parser.options()
    print(prepare_task(**options, sampling=runtime.template_sampling))
