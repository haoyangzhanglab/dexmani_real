import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.kinematics.robot_model import XHAND_RIGHT_URDF_PATH
from dexmani_real.observations.hand_template import hand_template_path
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import reject_if, require
from dexmani_real.utils.io import atomic_file

def generate_hand_template(runtime: RealConfig, *, overwrite: bool) -> Path:
    import trimesh

    path = hand_template_path(runtime)
    sampling = runtime.template_sampling
    reject_if(path.exists() and not overwrite, f"hand template exists: {path}", FileExistsError)

    meshes, link_names = [], []
    urdf = ET.parse(XHAND_RIGHT_URDF_PATH)
    for link in urdf.findall("link[visual]"):
        (visual,) = link.findall("visual")
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")

        mesh_path = XHAND_RIGHT_URDF_PATH.parent / mesh_tag.attrib["filename"]
        mesh = trimesh.load_mesh(mesh_path, process=False)

        # FK 提供连杆位姿，模板点需先从网格局部系变换到连杆系。
        origin = visual.find("origin")
        origin_attrs = origin.attrib if origin is not None else {}
        link_from_mesh = trimesh.transformations.compose_matrix(
            scale=np.fromstring(mesh_tag.get("scale", "1 1 1"), sep=" "),
            angles=np.fromstring(origin_attrs.get("rpy", "0 0 0"), sep=" "),
            translate=np.fromstring(origin_attrs.get("xyz", "0 0 0"), sep=" "),
        )
        mesh.apply_transform(link_from_mesh)

        if not np.isfinite(mesh.vertices).all() or not 0 < mesh.area < np.inf:
            raise ValueError(f"Invalid hand visual mesh: {link.attrib['name']}")
        if mesh.area < sampling.hand_min_area_m2:
            continue

        meshes.append(mesh)
        link_names.append(link.attrib["name"])

    require(meshes, f"No hand visual surfaces in {XHAND_RIGHT_URDF_PATH}")
    seeds = range(sampling.seed, sampling.seed + len(meshes))
    points_local, offsets = sample_mesh_surfaces(
        meshes, runtime.hand_num_points, seeds,
        candidates_per_point=sampling.candidates_per_point,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(
            stream,
            points=points_local,
            part_names=np.asarray(link_names),
            part_offsets=offsets,
        )
    return path

if __name__ == "__main__":
    parser = ConfigParser("从手部网格采样模板")
    parser.add_argument("--overwrite", action="store_true", help="替换已有结果")
    runtime, options = parser.options()
    print(generate_hand_template(runtime, **options))
