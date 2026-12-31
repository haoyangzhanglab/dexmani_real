"""手动 HOME 的桌面净距检查，所有几何量都在基座系下比较。"""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import NamedTuple
import numpy as np
from dexmani_real.kinematics.robot_model import (
    ARM_DOF,
    ARM_HAND_JOINT_NAMES,
    XARM7_JOINT_NAMES,
    XARM7_XHAND_RIGHT_URDF_PATH,
    XHAND_FINGER_OFFSETS,
)
from dexmani_real.utils import require

LIFT_HEIGHTS_M = (0.05, 0.10, 0.15)
LIFT_XY_LIMIT_M = 0.010
LIFT_ANGLE_RAD = np.deg2rad(1.0)
LIFT_SPEED_DEG_S = 10.0
_MAX_SUBDIVISIONS = 12
_ROUNDOFF_M = 1e-10

class UnsafePath(ValueError):
    """某条候选路径不可用。反馈、取消、超时及设备异常不属于路径失败。"""

class TableRisk(UnsafePath):
    """只有直接路径的桌面风险允许触发抬升试算。"""

class _PathPoint(NamedTuple):
    time_s: float
    q: np.ndarray
    speed_rad_s: np.ndarray
    workspace_margin_m: float
    angle_margin_rad: float
    clearance_m: float
    wrist_normal: np.ndarray
    wrist_height_m: float

class _Mesh(NamedTuple):
    joint: int
    name: str
    vertices: np.ndarray  # 父关节局部系
    radii: np.ndarray  # SDK 顺序，运动链上每个关节到最远顶点的距离上界

def _distance(vertices, placement, plane):
    normal = plane[:3]
    return float((vertices @ (placement.rotation.T @ normal)).min() + normal @ placement.translation + plane[3])

def _hull(vertices):
    from scipy.spatial import ConvexHull

    return vertices[ConvexHull(vertices).vertices]

@dataclass(frozen=True)
class ArmShape:
    """手形固定后将手部顶点合并到腕关节，复用 7 轴 FK。"""

    plane: np.ndarray
    vertices: tuple[np.ndarray, ...]

    def clearance(self, fk, arm) -> float:
        fk.forward(arm)
        return min(_distance(v, fk.data.oMi[i], self.plane) for i, v in enumerate(self.vertices, 1))

    def separating(self, fk, arm, velocity, height) -> bool:
        """检查起点最低点的法向速度，避免极短的先降后升被首个采样间隔掩盖。"""
        fk.pin.forwardKinematics(fk.model, fk.data, arm, velocity)
        for joint, vertices in enumerate(self.vertices, 1):
            pose = fk.data.oMi[joint]
            normal = pose.rotation.T @ self.plane[:3]
            distances = vertices @ normal + self.plane[:3] @ pose.translation + self.plane[3]
            active = vertices[distances <= height + _ROUNDOFF_M]
            if len(active):
                twist = fk.data.v[joint]
                speed = normal @ twist.linear + active @ np.cross(normal, twist.angular)
                if (speed < -1e-9).any():
                    return False
        return True

@cache
def _load_geometry():
    # 仅手动 HOME 需要网格和完整运动学模型。
    import pinocchio as pin
    import trimesh

    path = XARM7_XHAND_RIGHT_URDF_PATH
    model = pin.buildModelFromUrdf(str(path))
    names = ARM_HAND_JOINT_NAMES
    require(
        model.nq == model.nv == len(names) and set(model.names[1:]) == set(names),
        "HOME joint model mismatch",
    )
    require(tuple(model.names[1:ARM_DOF + 1]) == XARM7_JOINT_NAMES, "HOME arm order mismatch")
    indices = np.array([model.joints[model.getJointId(name)].idx_q for name in names])

    geometry = pin.buildGeomFromUrdf(
        model, str(path), pin.GeometryType.COLLISION, package_dirs=[str(path.parent)],
    )
    meshes = []
    for obj in geometry.geometryObjects:
        name = model.frames[obj.parentFrame].name
        if name == "link_base":
            require(obj.parentJoint == 0, "moving HOME base")
            continue

        require(obj.parentJoint > 0 and obj.meshPath, f"unsupported HOME geometry: {name}")
        vertices = np.asarray(trimesh.load_mesh(obj.meshPath, process=False).vertices) * obj.meshScale
        require(
            len(vertices) >= 4 and np.isfinite(vertices).all() and (obj.meshScale > 0).all(),
            f"invalid HOME mesh: {name}",
        )

        # 平面投影在凸包顶点上取得极值，内部顶点不影响最小净距。
        vertices = _hull(vertices) @ obj.placement.rotation.T + obj.placement.translation

        # 从远端向根关节累加，给出任意手形下的转动半径上界。
        radii = np.zeros(model.nq)
        joint = obj.parentJoint
        radius = np.linalg.norm(vertices, axis=1).max()
        while joint:
            radii[model.joints[joint].idx_q] = radius
            radius += np.linalg.norm(model.jointPlacements[joint].translation)
            joint = model.parents[joint]
        meshes.append(_Mesh(obj.parentJoint, name, vertices, radii[indices]))

    require(
        {mesh.joint for mesh in meshes} == set(range(1, model.njoints)),
        "incomplete HOME collision model",
    )
    return pin, model, indices, meshes

class HomeTable:
    def __init__(self, plane: np.ndarray, clearance_m: float):
        self.plane, self.margin = plane, clearance_m
        self.pin, self.model, self.indices, self.meshes = _load_geometry()
        self.data = self.model.createData()
        self.q = np.empty(self.model.nq)
        self.radii = np.stack([m.radii for m in self.meshes]).max(axis=0)

        offsets = XHAND_FINGER_OFFSETS
        self.fingers = []
        for start, end in pairwise(offsets):
            links = [m for m in self.meshes if m.radii[ARM_DOF + start] > 0]
            self.fingers.append((slice(start, end), links))
        self.finger_radius = max(m.radii[ARM_DOF:].sum() for m in self.meshes)

    def _place(self, arm, hand):
        self.q[self.indices[:ARM_DOF]] = arm
        self.q[self.indices[ARM_DOF:]] = hand
        require(np.isfinite(self.q).all(), "nonfinite HOME joint position")
        self.pin.forwardKinematics(self.model, self.data, self.q)

    def _height(self, mesh):
        return _distance(mesh.vertices, self.data.oMi[mesh.joint], self.plane)

    def clearance(self, arm, hand) -> float:
        self._place(arm, hand)
        return min(map(self._height, self.meshes))

    def arm_shape(self, hand) -> ArmShape:
        self._place(np.zeros(ARM_DOF), hand)
        groups: list[list[np.ndarray]] = [[] for _ in range(ARM_DOF)]
        wrist = self.data.oMi[ARM_DOF]
        for joint, _, vertices, _ in self.meshes:
            if joint > ARM_DOF:
                transform = wrist.actInv(self.data.oMi[joint])
                vertices = vertices @ transform.rotation.T + transform.translation
                joint = ARM_DOF
            groups[joint - 1].append(vertices)

        # 固定手形可复用整手凸包，减少臂进程逐帧检查的顶点数。
        vertices_by_joint = tuple(
            group[0] if len(group) == 1 else _hull(np.concatenate(group))
            for group in groups
        )
        return ArmShape(self.plane, vertices_by_joint)

    def check_fingers(self, arm, low, high, minimum_m, check) -> float:
        """指关节到位不同步，返回整个关节区间的净距下界。"""
        hand = (low + high) / 2
        floor_m = np.inf
        count = 0
        for section, links in self.fingers:
            radii = np.stack([m.radii[ARM_DOF:][section] for m in links])
            stack = [(low[section], high[section], 0)]
            while stack:
                count += 1
                if count % 32 == 0:
                    check()

                a, b, depth = stack.pop()
                mid, half_span_rad = (a + b) / 2, (b - a) / 2
                hand[section] = mid
                self._place(arm, hand)
                heights = np.array([self._height(m) for m in links])

                # 弦长不超过弧长，故可用半径乘转角保守估计净距损失。
                lower_m = (heights - radii @ half_span_rad).min()
                if lower_m >= minimum_m:
                    floor_m = min(floor_m, lower_m)
                    continue
                if heights.min() < minimum_m or depth >= _MAX_SUBDIVISIONS:
                    index = heights.argmin()
                    raise TableRisk(f"{links[index].name} finger sweep cannot clear {minimum_m * 1000:.1f} mm")

                axis = (radii.max(axis=0) * half_span_rad).argmax()
                left, right = b.copy(), a.copy()
                left[axis] = right[axis] = mid[axis]
                stack.extend(((a, left, depth + 1), (right, b, depth + 1)))
        return floor_m

    def lift_target(self, fk, start, height, lower, upper, check):
        from scipy.optimize import least_squares

        pose = fk.forward(start)
        goal = pose[:3, 3] + np.array([0.0, 0.0, height])
        rotation = pose[:3, :3]

        def error(q):
            check()
            current = fk.forward(q)
            dr = self.pin.log3(current[:3, :3] @ rotation.T)
            # 位置单位 m，姿态按 15 cm 力臂换算，弱正则仅约束冗余方向。
            return np.r_[current[:3, 3] - goal, 0.15 * dr, 0.002 * (q - start)]

        bounds = np.maximum(lower, start - np.pi / 4), np.minimum(upper, start + np.pi / 4)
        result = least_squares(error, start, bounds=bounds, max_nfev=45)
        require(result.success and np.linalg.norm(result.fun[:3]) <= 0.001, "HOME lift IK unreachable", UnsafePath)
        return result.x

    def check_path(self, fk, bounds, motion, hand, hand_tolerance, check, *, lift: bool) -> ArmShape:
        """采样点安全不能保证段内安全。用 Ruckig 运动上界判定，必要时二分。"""
        trajectory, samples, speed, acceleration = motion
        shape = self.arm_shape(hand)
        origin = fk.forward(samples[0])
        if lift:
            dz_m = fk.forward(samples[-1])[2, 3] - origin[2, 3]
            require(min(abs(dz_m - h) for h in LIFT_HEIGHTS_M) <= 0.001, "invalid HOME lift height", UnsafePath)

        dt_s = trajectory.duration / (len(samples) - 1)
        padding_m = self.finger_radius * hand_tolerance
        low, high = hand - hand_tolerance, hand + hand_tolerance
        count = 0

        def point(t, q=None) -> _PathPoint:
            nonlocal count
            count += 1
            if count % 32 == 0:
                check()

            position, velocity, _ = trajectory.at_time(t)
            if q is None:
                q = np.asarray(position)

            clearance_m = shape.clearance(fk, q)
            pose = fk.data.oMf[fk.eef_frame_id]
            xyz = pose.translation
            room_m = min((xyz - bounds[0]).min(), (bounds[1] - xyz).min())
            angle_margin_rad = np.inf
            if lift:
                room_m = min(room_m, LIFT_XY_LIMIT_M - np.linalg.norm(xyz[:2] - origin[:2, 3]))
                angle_margin_rad = LIFT_ANGLE_RAD - np.linalg.norm(self.pin.log3(pose.rotation @ origin[:3, :3].T))

            require(
                room_m >= 0 and angle_margin_rad >= 0,
                f"HOME path outside workspace or lift limits at {t:.3f}s", UnsafePath,
            )
            if not (clearance_m > 0 and (lift or clearance_m >= self.margin)):
                raise TableRisk(f"HOME clearance {clearance_m * 1000:.2f} mm at {t:.3f}s")
            wrist = fk.data.oMi[ARM_DOF]
            return _PathPoint(
                t, q, np.abs(velocity), room_m, angle_margin_rad, clearance_m,
                wrist.rotation.T @ self.plane[:3], self.plane[:3] @ wrist.translation + self.plane[3],
            )

        points = [point(i * dt_s, q) for i, q in enumerate(samples)]
        starts_near = lift and points[0].clearance_m < self.margin
        if starts_near:
            velocity = np.asarray(trajectory.at_time(0.0)[1])
            require(
                shape.separating(fk, samples[0], velocity, points[0].clearance_m),
                "HOME clearance decreases at start", TableRisk,
            )

        normal, finger_floor_m = points[0].wrist_normal, -np.inf

        def check_hand(p: _PathPoint, required_m: float) -> None:
            nonlocal normal, finger_floor_m
            # 手形区间固定。腕系下任一顶点的投影变化不超过顶点半径乘法向量之差的模。
            loss_m = self.radii[ARM_DOF - 1] * np.linalg.norm(p.wrist_normal - normal)
            if p.wrist_height_m + finger_floor_m - loss_m < required_m:
                floor_m = self.check_fingers(p.q, low, high, required_m, check)
                normal, finger_floor_m = p.wrist_normal, floor_m - p.wrist_height_m

        def interval(a: _PathPoint, b: _PathPoint, depth: int) -> None:
            # 任意时刻离最近端点最多半个区间，速度和加速度共同限制可达距离。
            half_dt_s = (b.time_s - a.time_s) / 2
            travel_rad = half_dt_s * np.minimum(
                speed, np.maximum(a.speed_rad_s, b.speed_rad_s) + acceleration * half_dt_s / 2,
            )
            drift_m = self.radii[:ARM_DOF] @ travel_rad
            pose_safe = (
                min(a.workspace_margin_m, b.workspace_margin_m) >= drift_m
                and min(a.angle_margin_rad, b.angle_margin_rad) >= travel_rad.sum()
            )

            escaping = starts_near and a.clearance_m < self.margin + padding_m
            if escaping and b.clearance_m < a.clearance_m - _ROUNDOFF_M:
                raise TableRisk("HOME clearance decreases during escape")
            minimum_m = 0.0 if escaping else self.margin
            lower_m = min(a.clearance_m, b.clearance_m) - drift_m

            # 脱离段即使没有接触风险，也要细分到 0.1 mm 内检查净距方向。
            if pose_safe and lower_m > minimum_m and (not escaping or drift_m <= 0.0001):
                if lower_m >= minimum_m + padding_m:
                    return
                try:
                    check_hand(a, minimum_m + drift_m)
                    check_hand(b, minimum_m + drift_m)
                    return
                except TableRisk:
                    if depth >= _MAX_SUBDIVISIONS or drift_m < 0.0001:
                        raise

            if depth >= _MAX_SUBDIVISIONS:
                if not pose_safe:
                    raise UnsafePath("HOME workspace or lift interval unresolved")
                raise TableRisk("HOME clearance interval unresolved")

            middle = point(a.time_s + half_dt_s)
            interval(a, middle, depth + 1)
            interval(middle, b, depth + 1)

        for i, (previous, current) in enumerate(pairwise(points)):
            if i % 32 == 0:
                check()
            interval(previous, current, 0)
        require(points[-1].clearance_m >= self.margin, "HOME lift did not clear table", TableRisk)
        return shape
