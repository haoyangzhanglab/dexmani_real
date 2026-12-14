"""离线生成手部 link 局部 XYZ 模板，运行时仅按 FK 变换组装。"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.config.perception import HandCloudConfig
from dexmani_real.geometry.robot_model import XARM7_XHAND_RIGHT_URDF_PATH
from dexmani_real.geometry.sampling import sample_mesh_surfaces
from dexmani_real.perception.features import HAND_TEMPLATE_DIR, hand_template_path
from dexmani_real.utils.io import atomic_file


def generate_hand_template(
    num_points: int,
    *,
    urdf_path: Path = XARM7_XHAND_RIGHT_URDF_PATH,
    output_dir: Path = HAND_TEMPLATE_DIR,
    overwrite: bool = False,
) -> Path:
    import trimesh

    path = hand_template_path(num_points, output_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Hand template already exists: {path}; use --overwrite to regenerate")
    meshes, names = [], []
    for link in ET.parse(urdf_path).getroot().findall("link"):
        if not link.attrib["name"].startswith("right_hand_"):
            continue
        visuals = link.findall("visual")
        if not visuals:
            continue
        (visual,) = visuals
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")
        mesh = trimesh.load_mesh(urdf_path.parent / mesh_tag.attrib["filename"], process=False)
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
        raise ValueError(f"No hand visual surfaces in {urdf_path}")

    points, offsets = sample_mesh_surfaces(meshes, num_points, seeds=range(len(meshes)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(stream, points=points, part_names=np.asarray(names), part_offsets=offsets)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-points", type=int, default=HandCloudConfig().num_points)
    parser.add_argument("--output-dir", type=Path, default=HAND_TEMPLATE_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    path = generate_hand_template(args.num_points, output_dir=args.output_dir, overwrite=args.overwrite)
    print(f"Saved {path}: {args.num_points} points")


if __name__ == "__main__":
    main()
