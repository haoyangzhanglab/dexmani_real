"""组合 URDF 的自碰撞与静态环境碰撞。"""

from itertools import combinations

import numpy as np

from dexmani_real.geometry.kinematics import sdk_q_indices
from dexmani_real.robot.model import (
    XARM7_JOINT_NAMES,
    XARM7_XHAND_RIGHT_URDF_PATH,
    XARM7_XHAND_SRDF_PATH,
    XHAND_MODEL_DIR,
)


class CollisionModel:
    def __init__(self, *, static_boxes=(), table_plane=None, margin_m):
        import pinocchio as pin
        from hppfcl.hppfcl import Box

        self.pin = pin
        urdf = str(XARM7_XHAND_RIGHT_URDF_PATH)
        self.model = pin.buildModelFromUrdf(urdf)
        self.sdk_q_indices = sdk_q_indices(self.model, with_arm=True)
        self.data = self.model.createData()
        self.geometry = pin.buildGeomFromUrdf(
            self.model, urdf, pin.GeometryType.COLLISION, package_dirs=[str(XHAND_MODEL_DIR)]
        )
        robot_count = self.geometry.ngeoms
        hand_geometry_ids = {
            index
            for index, geometry in enumerate(self.geometry.geometryObjects)
            if self.model.frames[geometry.parentFrame].name.startswith("right_hand_")
        }
        # 手内网格尚未验证，统一跳过；其余对保留同 parent joint 检查，再由 SRDF 排除。
        for first, second in combinations(range(robot_count), 2):
            if first in hand_geometry_ids and second in hand_geometry_ids:
                continue
            self.geometry.addCollisionPair(pin.CollisionPair(first, second))
        pin.removeCollisionPairs(self.model, self.geometry, str(XARM7_XHAND_SRDF_PATH))
        self.table_vertices = []
        if table_plane is not None:
            self.table_normal = np.asarray(table_plane[:3])
            self.table_min_projection = margin_m - table_plane[3]
            # 固定基座安装在桌面上，只检查运动网格到桌面的距离。
            self.table_vertices = [
                (i, np.asarray(obj.geometry.vertices()))
                for i, obj in enumerate(self.geometry.geometryObjects)
                if obj.parentJoint != 0
            ]

        self.environment_names = {}
        for index, box in enumerate(static_boxes):
            name = f"obstacle_{index}"
            placement = pin.SE3(np.eye(3), np.asarray(box.center_xyz_m))
            obstacle = pin.GeometryObject(f"environment::{name}", 0, 0, Box(*box.size_xyz_m), placement)
            obstacle_id = self.geometry.addGeometryObject(obstacle)
            self.environment_names[obstacle_id] = name
            for robot_id in range(robot_count):
                self.geometry.addCollisionPair(pin.CollisionPair(robot_id, obstacle_id))

        self.geometry_data = self.geometry.createData()
        for request in self.geometry_data.collisionRequests:
            request.security_margin = margin_m
        pin.computeBodyRadius(self.model, self.geometry, self.geometry_data)
        radii = np.array(self.geometry_data.radius)
        for joint in range(self.model.njoints - 1, 0, -1):
            parent = self.model.parents[joint]
            radii[parent] = max(radii[parent], radii[joint] + np.linalg.norm(
                self.model.jointPlacements[joint].translation))
        self.arm_radii = np.array([radii[self.model.getJointId(n)] for n in XARM7_JOINT_NAMES])
        if not np.isfinite(self.arm_radii).all() or np.any(self.arm_radii <= 0):
            raise ValueError("collision model has invalid arm geometry radii")

    def rejection(self, arm_qpos, hand_qpos):
        qpos = np.empty(self.model.nq)
        qpos[self.sdk_q_indices] = np.concatenate((arm_qpos, hand_qpos))
        # 命令限位由调用方检查；手部姿态按传入值参与几何计算。
        collided = self.pin.computeCollisions(
            self.model, self.data, self.geometry, self.geometry_data, qpos, True
        )
        if not collided:
            # 平面投影在三角面内是线性的，最小值出现在网格顶点。
            for index, vertices in self.table_vertices:
                pose = self.geometry_data.oMg[index]
                normal_local = pose.rotation.T @ self.table_normal
                lowest = np.einsum("ij,j->i", vertices, normal_local).min()
                projection = lowest + self.table_normal @ pose.translation
                if projection < self.table_min_projection:
                    return f"environment_collision: {self.link_name(index)}/table"
            return None
        index = next(
            i
            for i, result in enumerate(self.geometry_data.collisionResults)
            if result.isCollision()
        )
        pair = self.geometry.collisionPairs[index]
        kind = (
            "environment_collision" if pair.second in self.environment_names else "self_collision"
        )
        return f"{kind}: {self.link_name(pair.first)}/{self.link_name(pair.second)}"

    def link_name(self, geom_id):
        if geom_id in self.environment_names:
            return self.environment_names[geom_id]
        geometry = self.geometry.geometryObjects[geom_id]
        return self.model.frames[geometry.parentFrame].name
