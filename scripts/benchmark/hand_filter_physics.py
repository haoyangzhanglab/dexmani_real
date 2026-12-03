"""CPU PhysX pinch fixture. Takes only the benchmark's synthetic target stream."""

import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sapien

from dexmani_real.robot.model import XHAND_RIGHT_URDF_PATH, XHAND_SDK_JOINT_NAMES


def collision_urdf(folder):
    tree = ET.parse(XHAND_RIGHT_URDF_PATH)
    for link in tree.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str(XHAND_RIGHT_URDF_PATH.parent / mesh.attrib["filename"]))
    path = folder / "hand.urdf"
    tree.write(path)
    return path


def trial(path, targets, seconds, center, radius, offset_mm):
    center = center + [offset_mm / 1000, 0, 0]
    system = sapien.physx.PhysxCpuSystem()
    scene = sapien.Scene([system])
    hz = 240
    scene.set_timestep(1 / hz)
    loader = scene.create_urdf_loader()
    builder = loader.load_file_as_articulation_builder(str(path))
    for link in builder.link_builders:
        link.collision_groups = [1, 1, 1, 0x1F1F]  # dexmani_sim XHand self-collision groups
    hand = builder.build(fix_root_link=True)
    joints = hand.get_active_joints()
    order = [XHAND_SDK_JOINT_NAMES.index(j.name) for j in joints]
    assert sorted(order) == list(range(12))
    hand.set_qpos(targets[0, order])
    for joint in joints:
        joint.set_drive_property(stiffness=1000, damping=100, force_limit=50)
    ball_builder = scene.create_actor_builder()
    ball_builder.add_sphere_collision(
        radius=radius, density=1000.0, material=scene.create_physical_material(0.6, 0.5, 0.0)
    )
    ball_builder.initial_pose = sapien.Pose(center)
    ball = ball_builder.build(name="ball")
    body = ball.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.set_locked_motion_axes([True] * 6)
    release = round(seconds[36] * hz)
    stop = round(seconds[48] * hz)
    both = []
    heights = []
    onset = None
    for tick in range(stop):
        t = tick / hz
        frame = np.searchsorted(seconds, t, side="right") - 1
        hand.set_qf(hand.compute_passive_force())
        for joint, target in zip(joints, targets[frame, order], strict=True):
            joint.set_drive_target(target)
        if tick == release:
            body.set_locked_motion_axes([False] * 6)
        scene.step()
        contacts = set()
        for contact in system.get_contacts():
            bodies = [b.entity.name for b in contact.bodies]
            if "ball" in bodies and any(np.linalg.norm(p.impulse) > 1e-8 for p in contact.points):
                contacts.update(bodies)
        dual = all(any(f in name for name in contacts) for f in ("thumb", "index"))
        if dual and tick >= round(seconds[24] * hz) and onset is None:
            onset = 1000 * (t - seconds[24])
        if tick >= release:
            both.append(dual)
            heights.append(float(ball.pose.p[2]))
    return {
        "radius_mm": radius * 1000,
        "center_offset_x_mm": offset_mm,
        "first_dual_contact_after_close_ms": onset,
        "dual_contact_fraction_after_release": float(np.mean(both)),
        "final_drop_mm": 1000 * (center[2] - heights[-1]),
        "free_s": (stop - release) / hz,
        "retained_within_10mm": bool(np.linalg.norm(ball.pose.p - center) <= 0.01),
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    with np.load(out / "synthetic_physics_inputs.npz") as data, tempfile.TemporaryDirectory() as tmp:
        urdf = collision_urdf(Path(tmp))
        results = {
            mode: [
                trial(urdf, data[mode], data["seconds"], data["center"], radius, offset)
                for radius in (0.008, 0.012, 0.016)
                for offset in (-2, 0, 2)
            ]
            for mode in ("none", "one_euro")
        }
    result = {
        "sapien": sapien.__version__,
        "hz": 240,
        "density_kg_m3": 1000,
        "gravity_m_s2": -9.81,
        "stiffness": 1000,
        "damping": 100,
        "force_limit": 50,
        "results": results,
    }
    (out / "physics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
