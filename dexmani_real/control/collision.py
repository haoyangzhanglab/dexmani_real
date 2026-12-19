"""XHand 跨指网格检查与组合 URDF 的自碰撞、环境碰撞。"""

from functools import cache
from itertools import combinations

import numpy as np

from dexmani_real.geometry import robot_model
from dexmani_real.geometry.kinematics import HandFK, xhand_joint_indices


@cache
def _mesh_loader():
    """同一进程复用只读网格，各模型独立持有碰撞对、查询参数和运算缓冲。"""
    from hppfcl.hppfcl import CachedMeshLoader

    return CachedMeshLoader()


def _collision_geometry(model, urdf):
    import pinocchio as pin

    return pin.buildGeomFromUrdf(
        model,
        str(urdf),
        pin.GeometryType.COLLISION,
        package_dirs=[str(robot_model.XHAND_MODEL_DIR)],
        mesh_loader=_mesh_loader(),
    )


class FingerCollisions:
    """XHand 不同手指间的 URDF 网格相交，输入为 SDK 顺序的关节角。"""

    SUBDIVISIONS = 32
    _INTERIOR = np.arange(1, SUBDIVISIONS)[:, None] / SUBDIVISIONS

    def __init__(self, fk: HandFK):
        self.fk = fk
        model = fk.model
        self.geometry = _collision_geometry(model, robot_model.XHAND_RIGHT_URDF_PATH)
        # supports 从根关节开始，第一条活动关节标识手指。掌部与同指网格不参与。
        fingers = {
            i: model.supports[body.parentJoint][1]
            for i, body in enumerate(self.geometry.geometryObjects)
            if body.parentJoint
        }
        for i, j in combinations(fingers, 2):
            if fingers[i] != fingers[j]:
                self.geometry.addCollisionPair(fk.pin.CollisionPair(i, j))
        self.geometry_data = self.geometry.createData()
        # 只判相交，包围体已经分离时无需继续细分。碰撞裕量保持为零。
        for request in self.geometry_data.collisionRequests:
            request.break_distance = 0.0

    def intersects(self, qpos: np.ndarray) -> bool:
        fk = self.fk
        return fk.pin.computeCollisions(
            fk.model, fk.data, self.geometry, self.geometry_data, qpos[fk.sdk_to_urdf], True
        )

    def first_intersection(self, qpos: np.ndarray) -> str | None:
        """只在离线复核时定位首对相交的手指网格。"""
        if not self.intersects(qpos):
            return None
        index = next(i for i, result in enumerate(self.geometry_data.collisionResults) if result.isCollision())
        pair = self.geometry.collisionPairs[index]
        names = [
            self.fk.model.frames[self.geometry.geometryObjects[i].parentFrame].name for i in (pair.first, pair.second)
        ]
        return "/".join(names)

    def limit_step(
        self, previous: np.ndarray, target: np.ndarray, index_upper: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """返回可执行的手形和受限手指的关节掩码。起点已通过跨指检查。"""

        def blocked(goal: np.ndarray) -> bool:
            # 优先检查终点。两端分离时，拇指仍可能在中途穿过长指。
            if self.intersects(goal):
                return True
            return any(map(self.intersects, previous + self._INTERIOR * (goal - previous)))

        if np.array_equal(previous, target) or not blocked(target):
            return target, None
        requested = target
        clear = previous
        spread_limit = min(0.0, index_upper)
        if target[3] < spread_limit:
            # 食指内收时，单独让出侧向间隙可避免食指和中指互锁。
            spread = target.copy()
            spread[3] = spread_limit
            if not blocked(spread):
                clear = spread
        for _ in range(3):
            mid = (clear + target) / 2
            if blocked(mid):
                target = mid
            else:
                clear = mid
        # 一对手指相碰时，仍允许其余手指跟随。每次替换都检查完整手形。
        limited = np.zeros(robot_model.HAND_DOF, dtype=bool)
        for finger in robot_model.XHAND_FINGERS:
            if np.array_equal(clear[finger], requested[finger]):
                continue
            candidate = clear.copy()
            candidate[finger] = requested[finger]
            if blocked(candidate):
                limited[finger] = True
            else:
                clear = candidate
        return clear, limited


class CollisionModel:
    def __init__(self, *, static_boxes=(), table_plane=None, margin_m):
        import pinocchio as pin
        from hppfcl.hppfcl import Box

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(robot_model.XARM7_XHAND_RIGHT_URDF_PATH))
        self.sdk_q_indices = xhand_joint_indices(self.model, with_arm=True)
        self.data = self.model.createData()
        self.geometry = _collision_geometry(self.model, robot_model.XARM7_XHAND_RIGHT_URDF_PATH)
        robot_count = self.geometry.ngeoms
        hand_geometry_ids = {
            index
            for index, geometry in enumerate(self.geometry.geometryObjects)
            if self.model.frames[geometry.parentFrame].name.startswith("right_hand_")
        }
        # 整机检查跳过手内几何。VR 重定向的跨指检查由 FingerCollisions 单独处理。
        for first, second in combinations(range(robot_count), 2):
            if first in hand_geometry_ids and second in hand_geometry_ids:
                continue
            self.geometry.addCollisionPair(pin.CollisionPair(first, second))
        pin.removeCollisionPairs(self.model, self.geometry, str(robot_model.XARM7_XHAND_SRDF_PATH))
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
            radii[parent] = max(
                radii[parent], radii[joint] + np.linalg.norm(self.model.jointPlacements[joint].translation)
            )
        self.arm_radii = np.array([radii[self.model.getJointId(n)] for n in robot_model.XARM7_JOINT_NAMES])
        if not np.isfinite(self.arm_radii).all() or np.any(self.arm_radii <= 0):
            raise ValueError("collision model has invalid arm geometry radii")

    def rejection(self, arm_qpos, hand_qpos):
        qpos = np.empty(self.model.nq)
        qpos[self.sdk_q_indices] = np.concatenate((arm_qpos, hand_qpos))
        # 命令限位由调用方检查；手部姿态按传入值参与几何计算。
        collided = self.pin.computeCollisions(self.model, self.data, self.geometry, self.geometry_data, qpos, True)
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
        index = next(i for i, result in enumerate(self.geometry_data.collisionResults) if result.isCollision())
        pair = self.geometry.collisionPairs[index]
        kind = "environment_collision" if pair.second in self.environment_names else "self_collision"
        return f"{kind}: {self.link_name(pair.first)}/{self.link_name(pair.second)}"

    def link_name(self, geom_id):
        if geom_id in self.environment_names:
            return self.environment_names[geom_id]
        geometry = self.geometry.geometryObjects[geom_id]
        return self.model.frames[geometry.parentFrame].name
