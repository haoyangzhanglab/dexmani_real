"""在 XHand 各连杆局部坐标系采样，载入时按模板点序绑定 FK 帧。"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from dexmani_real.configs.perception.pointcloud import TemplateSamplingConfig
from dexmani_real.geometry.sampling import geometry_id, sample_mesh_surfaces, validate_point_segments
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.kinematics.robot_model import XHAND_RIGHT_URDF_PATH
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils.io import atomic_file

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"


def hand_template_path(num_points: int, directory: str | Path | None = None) -> Path:
    if type(num_points) is not int or num_points < 1:
        raise ValueError("hand_num_points must be a positive integer")
    if directory is not None and not str(directory).strip():
        raise ValueError("hand_template_dir must be a non-empty path or null")
    root = HAND_TEMPLATE_DIR if directory is None else Path(directory).expanduser()
    return root / f"hand_{num_points}.npz"


def load_hand_template(fk: XHandKinematics, num_points: int, directory: str | Path | None = None):
    """模板中的 link 顺序决定 FK 帧顺序，点序在所有观测中固定。"""
    path = hand_template_path(num_points, directory)
    with np.load(path, allow_pickle=False) as template:
        points, names, offsets = template["points"], template["part_names"], template["part_offsets"]
    validate_point_segments(points, names, offsets, num_points=num_points, label=str(path))
    frames = tuple(fk.model.getFrameId(name) for name in names.tolist())
    if max(frames) >= fk.model.nframes:
        raise ValueError(f"Hand template names a link missing from the FK model: {path}")
    identity = geometry_id(
        np.asarray(names.tolist(), dtype="<U"), offsets.astype("<i8", copy=False), points.astype("<f4", copy=False)
    )
    return points, offsets, frames, identity


def generate_hand_template(
    num_points: int, *, sampling: TemplateSamplingConfig, output_dir: str | Path | None = None, overwrite: bool = False
) -> Path:
    """生成每个连杆的局部点。固定点序使同一批模板可在整段示教中复用。"""
    import trimesh
    from scipy.spatial.transform import Rotation

    path = hand_template_path(num_points, output_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Hand template already exists: {path}; use --overwrite to regenerate")
    meshes, names = [], []
    for link in ET.parse(XHAND_RIGHT_URDF_PATH).findall("link[visual]"):
        (visual,) = link.findall("visual")
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")
        mesh = trimesh.load_mesh(XHAND_RIGHT_URDF_PATH.parent / mesh_tag.attrib["filename"], process=False)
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
        # 默认与仿真一致，剔除辅助标记并保留 bend links。
        if mesh.area < sampling.hand_min_area_m2:
            continue
        meshes.append(mesh)
        names.append(link.attrib["name"])
    if not meshes:
        raise ValueError(f"No hand visual surfaces in {XHAND_RIGHT_URDF_PATH}")

    points, offsets = sample_mesh_surfaces(
        meshes,
        num_points,
        seeds=range(sampling.seed, sampling.seed + len(meshes)),
        candidates_per_point=sampling.candidates_per_point,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(stream, points=points, part_names=np.asarray(names), part_offsets=offsets)
    return path
