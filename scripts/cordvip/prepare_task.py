"""从米制 CAD 或参考图准备任务跟踪网格。"""

import argparse
import gc
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from dexmani_real.perception.hoi import (
    METRIC_MESH_PATH,
    TRACKING_MESH_NAME,
    task_objects,
)
from dexmani_real.utils.io import publish

ROOT = Path(__file__).resolve().parents[2]


def prepare_tracking_mesh(mesh_path: Path, scaling: dict) -> None:
    target = mesh_path.with_name(TRACKING_MESH_NAME)
    source_mtime_ns = mesh_path.stat().st_mtime_ns
    current = target.is_file() and target.stat().st_mtime_ns == source_mtime_ns
    axis = scaling.get("size_axis")
    if current and axis is None:
        return
    from cordvip_geometry.mesh import MAX_MESH_FACES, load_mesh, simplify_mesh

    mesh = load_mesh(mesh_path)
    if axis is not None:
        size = scaling["size_meters"]
        if not np.isclose(mesh.extents["xyz".index(axis)], size, rtol=1e-4, atol=1e-6):
            raise ValueError(f"{mesh_path}: 米制网格的 {axis} 尺寸与实测 {size} m 不一致")
    if current:
        return
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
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
        os.utime(temporary, ns=(source_mtime_ns, source_mtime_ns))
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"已准备跟踪网格：{target}")


def prepare_task(task):
    task = Path(task).expanduser().resolve()
    pending = []
    for obj in task_objects(task):
        name = obj["name"]
        directory = task / name
        mesh_path = directory / METRIC_MESH_PATH
        existing = mesh_path.exists()
        scaling = {
            key: obj[key] for key in ("scale_to_meters", "size_axis", "size_meters") if key in obj
        }
        if not existing or any(value is not None for value in scaling.values()):
            from cordvip_geometry.mesh import validate_scale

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

        pending.append((obj, image_path, mesh_path, directory / "reconstruction", scaling, parameters))
    if not pending:
        print(f"复用任务 Mesh：{task}")
        return

    import torch
    from cordvip_geometry.mesh import scale_mesh
    from cordvip_geometry.reconstruction import load_shape_model, reconstruct_mesh
    from cordvip_geometry.segmentation import SAM2Segmenter
    from cordvip_geometry.visualization import choose, load_rgb_image, save_selection
    from cordvip_geometry.weights import DEFAULT_MODELS_DIR, resolve_sam_model
    from PIL import Image

    models_dir = ROOT / DEFAULT_MODELS_DIR
    checkpoint, config = resolve_sam_model(models_dir)
    segmenter = SAM2Segmenter(
        ROOT,
        checkpoint,
        config,
        models_dir,
    )
    for obj, image_path, _, output, _, _ in pending:
        rgb = load_rgb_image(image_path)
        candidates = segmenter.predict(rgb, obj["prompt"])
        index = choose(rgb, candidates, obj.get("instance"), headless=True)
        output.mkdir(parents=True, exist_ok=True)
        save_selection(output, rgb, candidates, index)

    del segmenter, rgb, candidates
    gc.collect()
    torch.cuda.empty_cache()

    model = load_shape_model(ROOT, models_dir)
    for _, _, mesh_path, output, scaling, parameters in pending:
        with Image.open(output / "foreground_rgba.png") as image:
            mesh = reconstruct_mesh(model, image, **parameters)
        mesh.export(output / "mesh_unscaled.obj")
        metric_mesh = scale_mesh(mesh, **scaling)
        mesh_path.parent.mkdir(exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{mesh_path.name}.", dir=mesh_path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                metric_mesh.export(stream, file_type="obj")
            publish(temporary, mesh_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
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
