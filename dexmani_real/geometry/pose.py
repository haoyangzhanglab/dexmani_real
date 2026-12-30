from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.utils import require

EEF_POSE_DIM = 9  # XYZ + rot6d

ROT6D_MIN_BASIS_NORM = 1e-4
ROT6D_MIN_ORTHOGONAL_RATIO = 1e-4

ROTATION_ATOL = 1e-6
HOMOGENEOUS_ATOL = 1e-9
QUAT_NORM_EPS = 1e-12

class DegenerateRotationError(ValueError):
    """有限的 rot6d 基向量无法确定旋转。"""

def is_proper_rotation(rotation: np.ndarray, *, atol: float):
    """逐矩阵检查 RᵀR = I 和 det(R) = 1，保留批次维。"""
    gram = rotation.swapaxes(-1, -2) @ rotation
    orthogonal = (np.abs(gram - np.eye(3)) <= atol).all(axis=(-2, -1))
    return orthogonal & (np.abs(np.linalg.det(rotation) - 1) <= atol)

def validate_rigid_transform(value, *, label: str) -> np.ndarray:
    matrix = np.asarray(value)
    require(matrix.dtype.kind in "fiu", f"{label} must contain real numeric coefficients")

    matrix = matrix.astype(np.float64)
    require(
        matrix.shape == (4, 4) and np.isfinite(matrix).all(),
        f"{label} must be a finite (4, 4) transform",
    )
    require(
        np.allclose(matrix[3], (0, 0, 0, 1), atol=HOMOGENEOUS_ATOL, rtol=0),
        "invalid final SE(3) row",
    )
    require(
        is_proper_rotation(matrix[:3, :3], atol=ROTATION_ATOL),
        f"{label} must have a proper SO(3) rotation",
    )

    matrix.setflags(write=False)
    return matrix

def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """行向量约定下 X_A = X_B Rᵀ + t。点集 [..., N, 3] 与 T_A_from_B 的批次维可广播。"""
    transformed = points @ transform[..., :3, :3].swapaxes(-1, -2)
    transformed += transform[..., None, :3, 3]
    return transformed

def normalize_quat_wxyz(value) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float64)
    require(quat.shape == (4,), "expected a (4,) WXYZ quaternion")

    norm = float(np.linalg.norm(quat))
    require(QUAT_NORM_EPS < norm < np.inf, "quaternion norm must be finite and nonzero")
    return quat / norm

@dataclass(slots=True)
class Pose:
    """位置单位米，四元数顺序 WXYZ。"""

    p: np.ndarray
    q: np.ndarray

    def __post_init__(self) -> None:
        self.p, self.q = (
            np.asarray(self.p, dtype=np.float64).reshape(3),
            normalize_quat_wxyz(self.q),
        )
        require(np.isfinite(self.p).all(), "Pose position must be finite")

def eef_pose_columns(transform: np.ndarray) -> tuple[np.ndarray, ...]:
    """观测与动作按相同顺序编码末端位姿 [p, R[:, 0], R[:, 1]]。"""
    return transform[..., :3, 3], transform[..., :3, 0], transform[..., :3, 1]

def rot6d_to_quat_wxyz(r6: np.ndarray) -> np.ndarray:
    """对按列排列的 rot6d 做 Gram–Schmidt 正交化，返回 [4] 或 [T, 4] 的 WXYZ 四元数。"""
    rot6d = np.asarray(r6, dtype=np.float64)
    require(
        rot6d.ndim in (1, 2) and rot6d.shape[-1] == 6 and np.isfinite(rot6d).all(),
        "expected finite rot6d values",
    )

    columns = rot6d.reshape(*rot6d.shape[:-1], 2, 3)
    norms = np.sqrt((columns * columns).sum(axis=-1))
    require(
        np.isfinite(norms).all() and (norms >= ROT6D_MIN_BASIS_NORM).all(),
        "invalid rot6d basis",
        DegenerateRotationError,
    )

    a1 = columns[..., 0, :]
    x = a1 / norms[..., :1]

    a2 = columns[..., 1, :]
    y = a2 - (a2 * x).sum(axis=-1, keepdims=True) * x
    y_norm = np.sqrt((y * y).sum(axis=-1, keepdims=True))

    # 用 sin(θ) 判断近共线，避免阈值随第二列的尺度变化。
    sin_angle = y_norm / norms[..., 1:]
    require(
        np.isfinite(y_norm).all() and (sin_angle >= ROT6D_MIN_ORTHOGONAL_RATIO).all(),
        "collinear rot6d basis",
        DegenerateRotationError,
    )

    y /= y_norm
    rotation = np.stack((x, y, np.cross(x, y)), axis=-1)
    return Rotation.from_matrix(rotation).as_quat(scalar_first=True)
