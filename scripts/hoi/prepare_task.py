"""从米制 CAD 或参考图准备任务跟踪网格。"""

import argparse
import gc
import shutil
from pathlib import Path

import numpy as np

from dexmani_real import PROJECT_DIR
from dexmani_real.perception.hoi import (
    METRIC_MESH_PATH,
    TRACKING_MESH_NAME,
    task_objects,
)
from dexmani_real.utils.io import atomic_file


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


def prepare_task(task):
    """已有米制 CAD 直接生成跟踪网格。缺少 CAD 时先核对整批重建输入，再加载模型。"""
    from cordvip_geometry.mesh import validate_scale

    task = Path(task).expanduser().resolve()
    images, meshes = [], []
    for obj in task_objects(task):
        name = obj["name"]
        directory = task / name
        mesh_path = directory / METRIC_MESH_PATH
        existing = mesh_path.exists()
        scaling = {
            key: obj[key] for key in ("scale_to_meters", "size_axis", "size_meters") if obj.get(key) is not None
        }
        if not existing or scaling:
            try:
                validate_scale(**scaling)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
        if existing:
            prepare_tracking_mesh(mesh_path, scaling)
            continue

        image = obj.get("image", "reference.jpg")
        if not isinstance(image, str) or not image:
            raise ValueError(f"{name}: image 必须为非空路径字符串")
        image_path = directory / image
        if not image_path.is_file():
            raise FileNotFoundError(f"{name}: 参考图不存在或不是文件：{image_path}")
        instance = obj.get("instance")
        if instance is not None and (type(instance) is not int or instance < 0):
            raise ValueError(f"{name}: instance 必须为非负整数")
        from cordvip_geometry.reconstruction import validate_reconstruction_parameters

        parameters = {
            key: obj[key] for key in ("seed", "steps", "octree_resolution", "num_chunks") if key in obj
        }
        try:
            validate_reconstruction_parameters(**parameters)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error

        output = directory / "reconstruction"
        images.append((image_path, obj["prompt"], instance, output))
        meshes.append((output, mesh_path, scaling, parameters))

    if not images:
        print(f"已由现有米制网格准备跟踪资产：{task}")
        return

    import torch
    from cordvip_geometry.weights import DEFAULT_MODELS_DIR

    models_dir = PROJECT_DIR / DEFAULT_MODELS_DIR
    _segment_images(images, models_dir)
    # 分割模型已离开作用域，加载重建模型前释放显存。
    gc.collect()
    torch.cuda.empty_cache()
    _reconstruct_meshes(meshes, models_dir)


def _segment_images(images, models_dir):
    from cordvip_geometry.segmentation import SAM2Segmenter
    from cordvip_geometry.visualization import choose, load_rgb_image, save_selection
    from cordvip_geometry.weights import resolve_sam_model

    checkpoint, config = resolve_sam_model(models_dir)
    segmenter = SAM2Segmenter(PROJECT_DIR, checkpoint, config, models_dir)
    for image_path, prompt, instance, output in images:
        rgb = load_rgb_image(image_path)
        candidates = segmenter.predict(rgb, prompt)
        index = choose(rgb, candidates, instance, headless=True)
        output.mkdir(parents=True, exist_ok=True)
        save_selection(output, rgb, candidates, index)


def _reconstruct_meshes(meshes, models_dir):
    from cordvip_geometry.mesh import scale_mesh
    from cordvip_geometry.reconstruction import load_shape_model, reconstruct_mesh
    from PIL import Image

    model = load_shape_model(PROJECT_DIR, models_dir)
    for output, mesh_path, scaling, parameters in meshes:
        with Image.open(output / "foreground_rgba.png") as image:
            mesh = reconstruct_mesh(model, image, **parameters)
        mesh.export(output / "mesh_unscaled.obj")
        metric_mesh = scale_mesh(mesh, **scaling)
        mesh_path.parent.mkdir(exist_ok=True)
        with atomic_file(mesh_path, "wb", overwrite=False) as stream:
            metric_mesh.export(stream, file_type="obj")
        prepare_tracking_mesh(mesh_path, scaling)
        print(f"已保存米制 Mesh：{mesh_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task-dir", type=Path, required=True, help="任务资产目录；相对 cwd，支持 ~")
    args = parser.parse_args(argv)
    prepare_task(args.task_dir)
    return 0


if __name__ == "__main__":
    main()
