from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.utils import require

EEF_POSE_DIM = 9  # XYZ 和旋转矩阵的前两列。
ROT6D_MIN_BASIS_NORM = 1e-4
ROT6D_MIN_ORTHOGONAL_RATIO = 1e-4

ROTATION_ATOL = 1e-6
HOMOGENEOUS_ATOL = 1e-9
QUAT_NORM_EPS = 1e-12

class DegenerateRotationError(ValueError):
    """有限的 rot6d 基向量无法确定旋转。"""

def is_proper_rotation(rotation: np.ndarray, *, atol: float):
    gram = rotation.swapaxes(-1, -2) @ rotation
    orthogonal = (np.abs(gram - np.eye(3)) <= atol).all(axis=(-2, -1))
    return orthogonal & (np.abs(np.linalg.det(rotation) - 1) <= atol)

def validate_rigid_transform(value, *, label):
    matrix = np.asarray(value)
    require(matrix.dtype.kind in "fiu", f"{label} must contain real numeric coefficients")
    matrix = matrix.astype(np.float64)
    require(
        matrix.shape == (4, 4) and np.isfinite(matrix).all(),
        f"{label} must be a finite (4, 4) transform",
    )
    require(np.allclose(matrix[3], (0, 0, 0, 1), atol=HOMOGENEOUS_ATOL, rtol=0), "invalid final SE(3) row")
    require(
        is_proper_rotation(matrix[:3, :3], atol=ROTATION_ATOL),
        f"{label} must have a proper SO(3) rotation",
    )

    matrix.setflags(write=False)
    return matrix

def normalize_quat_wxyz(value):
    quat = np.asarray(value, dtype=np.float64)
    require(quat.shape == (4,), "expected a (4,) WXYZ quaternion")
    norm = float(np.linalg.norm(quat))
    require(QUAT_NORM_EPS < norm < np.inf, "quaternion norm must be finite and nonzero")
    return quat / norm

@dataclass
class Pose:
    """位置单位米，四元数顺序 WXYZ。"""

    p: np.ndarray
    q: np.ndarray

    def __post_init__(self) -> None:
        self.p, self.q = np.asarray(self.p, dtype=np.float64).reshape(3), normalize_quat_wxyz(self.q)
        require(np.isfinite(self.p).all(), "Pose position must be finite")

def eef_pose_columns(transform: np.ndarray) -> tuple[np.ndarray, ...]:
    """观测和动作共用 XYZ、旋转矩阵前两列的顺序。"""
    return transform[..., :3, 3], transform[..., :3, 0], transform[..., :3, 1]

def rot6d_to_quat_wxyz(r6: np.ndarray) -> np.ndarray:
    """对当前策略动作的两列做 Gram-Schmidt 正交化，返回 WXYZ。"""
    values = np.asarray(r6, dtype=np.float64)
    require(values.shape == (6,) and np.isfinite(values).all(), "expected six finite rot6d values")

    basis = values.reshape(2, 3)
    norms = np.linalg.norm(basis, axis=1)
    require(
        np.isfinite(norms).all() and norms.min() >= ROT6D_MIN_BASIS_NORM,
        "invalid rot6d basis",
        DegenerateRotationError,
    )

    x, y = basis[0] / norms[0], basis[1]
    y = y - np.sum(y * x) * x
    y_norm = np.linalg.norm(y, axis=0)
    require(
        np.isfinite(y_norm) and y_norm / norms[1] >= ROT6D_MIN_ORTHOGONAL_RATIO,
        "collinear rot6d basis",
        DegenerateRotationError,
    )
    y /= y_norm
    rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
    return rotation.as_quat(scalar_first=True)
