"""WXYZ 四元数、列序 rot6d 与刚体变换。"""

from dataclasses import dataclass

import numpy as np

EEF_POSE_DIM = 9  # XYZ 和旋转矩阵的前两列。
WXYZ_TO_XYZW = np.array([1, 2, 3, 0], dtype=np.intp)
XYZW_TO_WXYZ = np.array([3, 0, 1, 2], dtype=np.intp)
ROT6D_MIN_BASIS_NORM = 1e-4
ROT6D_MIN_ORTHOGONAL_RATIO = 1e-4

ROTATION_ATOL = 1e-6
HOMOGENEOUS_ATOL = 1e-9
QUAT_NORM_EPS = 1e-12


class DegenerateRotationError(ValueError):
    """有限的 rot6d 基向量无法确定旋转。"""


def is_proper_rotation(rotation: np.ndarray, *, atol: float):
    """逐个判断有限的 (..., 3, 3) 矩阵是否正交且行列式为 +1。"""
    gram = rotation.swapaxes(-1, -2) @ rotation
    orthogonal = (np.abs(gram - np.eye(3)) <= atol).all(axis=(-2, -1))
    return orthogonal & (np.abs(np.linalg.det(rotation) - 1) <= atol)


def validate_rigid_transform(value, *, label="transform"):
    matrix = np.asarray(value)
    if matrix.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real numeric coefficients")
    matrix = matrix.astype(np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{label} must be a finite (4, 4) transform")
    if not np.allclose(matrix[3], (0, 0, 0, 1), atol=HOMOGENEOUS_ATOL, rtol=0):
        raise ValueError(f"{label} must have homogeneous final row")
    if not is_proper_rotation(matrix[:3, :3], atol=ROTATION_ATOL):
        raise ValueError(f"{label} must have a proper SO(3) rotation")
    return matrix


def normalize_quat_wxyz(value):
    quat = np.asarray(value, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError("expected a (4,) WXYZ quaternion")
    norm = float(np.linalg.norm(quat))
    if not QUAT_NORM_EPS < norm < np.inf:
        raise ValueError("quaternion norm must be finite and nonzero")
    return quat / norm


@dataclass
class Pose:
    """位置单位米，四元数顺序 WXYZ。"""

    p: np.ndarray
    q: np.ndarray

    def __post_init__(self) -> None:
        self.p = np.asarray(self.p, dtype=np.float64).reshape(3)
        self.q = normalize_quat_wxyz(self.q)
        if not np.isfinite(self.p).all():
            raise ValueError("Pose position must be finite")


def rot6d_to_quat_wxyz(r6: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rot6d_to_rotmat(r6)).as_quat()[..., XYZW_TO_WXYZ]


def encode_eef_pose(transform: np.ndarray) -> np.ndarray:
    """将内部 SE(3) 编码为外部 XYZ+列序 rot6d，支持 (...,4,4)。"""
    return np.concatenate((transform[..., :3, 3], transform[..., :3, 0], transform[..., :3, 1]), axis=-1)


def rot6d_to_rotmat(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt 将 (...,6) 列序 rot6d 还原为 (...,3,3) 旋转矩阵。"""
    values = np.asarray(r6, dtype=np.float64)
    if values.shape[-1:] != (6,) or not np.isfinite(values).all():
        raise ValueError("rot6d must have finite shape (...,6)")
    basis = values.reshape(*values.shape[:-1], 2, 3)
    norms = np.linalg.norm(basis, axis=-1)
    if not np.isfinite(norms).all() or (norms < ROT6D_MIN_BASIS_NORM).any():
        raise DegenerateRotationError("rot6d contains a zero or unrepresentable basis")

    unit_first = basis[..., 0, :] / norms[..., :1]
    second = basis[..., 1, :]
    orthogonal_second = second - np.sum(second * unit_first, axis=-1, keepdims=True) * unit_first
    orthogonal_norm = np.linalg.norm(orthogonal_second, axis=-1, keepdims=True)
    if not np.isfinite(orthogonal_norm).all() or (orthogonal_norm / norms[..., 1:] < ROT6D_MIN_ORTHOGONAL_RATIO).any():
        raise DegenerateRotationError("rot6d contains a near-collinear basis")
    unit_second = orthogonal_second / orthogonal_norm
    return np.stack((unit_first, unit_second, np.cross(unit_first, unit_second)), axis=-1)
