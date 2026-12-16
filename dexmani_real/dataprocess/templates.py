"""从 XHand 连杆和任务网格生成固定点序的手物点云模板。"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.perception import HOI_MAX_OBJECTS, HOI_MIN_POINTS_PER_OBJECT, HOI_NUM_POINTS
from dexmani_real.geometry.kinematics import xhand_urdf
from dexmani_real.geometry.robot_model import XARM7_XHAND_RIGHT_URDF_PATH
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.perception.features import HAND_TEMPLATE_DIR, hand_template_path
from dexmani_real.perception.hoi import load_hoi_task, task_objects, tracking_mesh_path
from dexmani_real.utils.io import atomic_file


def generate_hand_template(num_points: int, *, output_dir: Path = HAND_TEMPLATE_DIR, overwrite: bool = False) -> Path:
    import trimesh

    path = hand_template_path(num_points, output_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Hand template already exists: {path}; use --overwrite to regenerate")
    meshes, names = [], []
    for link in xhand_urdf().findall("link[visual]"):
        (visual,) = link.findall("visual")
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")
        mesh = trimesh.load_mesh(XARM7_XHAND_RIGHT_URDF_PATH.parent / mesh_tag.attrib["filename"], process=False)
        mesh.apply_scale(np.fromstring(mesh_tag.get("scale", "1 1 1"), sep=" "))
        origin = visual.find("origin")
        if origin is not None:
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            mesh.apply_transform(transform)
        if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.area) or mesh.area <= 0:
            raise ValueError(f"Invalid hand visual mesh: {link.attrib['name']}")
        # 与仿真一致，剔除小于 1 cm² 的辅助标记，保留 bend links。
        if mesh.area < 1e-4:
            continue
        meshes.append(mesh)
        names.append(link.attrib["name"])
    if not meshes:
        raise ValueError(f"No hand visual surfaces in {XARM7_XHAND_RIGHT_URDF_PATH}")

    points, offsets = sample_mesh_surfaces(meshes, num_points, seeds=range(len(meshes)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(stream, points=points, part_names=np.asarray(names), part_offsets=offsets)
    return path


def sample_template(task, *, overwrite=False):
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
    points, offsets = sample_mesh_surfaces(
        meshes, HOI_NUM_POINTS, minimum=HOI_MIN_POINTS_PER_OBJECT, seeds=[0] * len(meshes)
    )
    template = {"points_local": points, "object_names": np.asarray(names), "offsets": offsets}
    output.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez(stream, **template)
    return output
