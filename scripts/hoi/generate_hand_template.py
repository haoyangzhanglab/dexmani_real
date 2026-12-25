import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry import sampling as mesh_sampling
from dexmani_real.kinematics.robot_model import XHAND_RIGHT_URDF_PATH
from dexmani_real.observations.point_cloud import hand_template_path
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.io import atomic_file

def generate_hand_template(runtime: RealConfig, *, overwrite: bool) -> Path:
    import trimesh
    path = hand_template_path(runtime)
    sampling = runtime.template_sampling
    reject_if(path.exists() and not overwrite, f"hand template exists: {path}", FileExistsError)
    meshes, names = [], []
    for link in ET.parse(XHAND_RIGHT_URDF_PATH).findall("link[visual]"):
        (visual, ) = link.findall("visual")
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")
        mesh = trimesh.load_mesh(XHAND_RIGHT_URDF_PATH.parent / mesh_tag.attrib["filename"], process=False)
        origin = visual.find("origin")
        pose = origin.attrib if origin is not None else {}
        transform = trimesh.transformations.compose_matrix(scale=np.fromstring(mesh_tag.get("scale", "1 1 1"), sep=" "),
                                                           angles=np.fromstring(pose.get("rpy", "0 0 0"), sep=" "),
                                                           translate=np.fromstring(pose.get("xyz", "0 0 0"), sep=" "))
        mesh.apply_transform(transform)
        if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.area) or mesh.area <= 0:
            raise ValueError(f"Invalid hand visual mesh: {link.attrib['name']}")
        if mesh.area < sampling.hand_min_area_m2:  # 默认与仿真一致，剔除辅助标记并保留 bend links。
            continue
        meshes.append(mesh)
        names.append(link.attrib["name"])
    require(meshes, f"No hand visual surfaces in {XHAND_RIGHT_URDF_PATH}")
    seeds = range(sampling.seed, sampling.seed + len(meshes))
    points, offsets = mesh_sampling.sample_mesh_surfaces(meshes, runtime.hand_num_points, seeds, sampling)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(stream, points=points, part_names=np.asarray(names), part_offsets=offsets)
    return path

if __name__ == "__main__":
    parser = ConfigParser("从手部网格采样模板")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    with parser.options() as (cfg, opts):
        print(generate_hand_template(cfg, **opts))
