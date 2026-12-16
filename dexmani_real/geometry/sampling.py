"""网格表面采样、点云最远点采样与分段模板变换。"""

import hashlib
import json
from itertools import pairwise

import numpy as np


def sample_mesh_surfaces(meshes, num_points: int, *, seeds, minimum: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """按面积分配点数，余数相同时保留输入顺序。返回各网格局部坐标和分段起点。"""
    areas = np.asarray([mesh.area for mesh in meshes], dtype=np.float64)
    quota = (num_points - minimum * len(areas)) * (areas / areas.sum())
    counts = np.floor(quota).astype(np.int64)
    order = np.argsort(-(quota - counts), kind="stable")
    counts += minimum
    counts[order[: num_points - int(counts.sum())]] += 1
    if np.any(counts <= 0):
        raise ValueError("Point budget leaves a surface without samples; increase num_points")
    clouds = [_sample_surface(mesh, int(count), seed) for mesh, count, seed in zip(meshes, counts, seeds, strict=True)]
    return np.concatenate(clouds), np.r_[0, np.cumsum(counts)]


def validate_point_segments(
    points: np.ndarray, names: np.ndarray, offsets: np.ndarray, *, num_points: int, label: str
) -> None:
    """校验固定点序模板中按对象或连杆划分的连续分段。"""
    if names.ndim != 1 or names.dtype.kind != "U" or not len(names) or len(set(names)) != len(names):
        raise ValueError(f"{label}: names must be a nonempty 1-D array of unique Unicode strings")
    if points.shape != (num_points, 3) or points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError(f"{label}: points must be finite float32 values of shape ({num_points}, 3)")
    # 直接比较相邻值，避免整数差分溢出。
    if (
        offsets.dtype.kind not in "iu"
        or offsets.shape != (len(names) + 1,)
        or offsets[0] != 0
        or offsets[-1] != num_points
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise ValueError(f"{label}: offsets must be strictly increasing integers from 0 to {num_points}")


def template_digest(points: np.ndarray, names: np.ndarray, offsets: np.ndarray) -> str:
    """连杆或物体的顺序、分段和局部坐标共同决定点序。与 npz 压缩方式无关。"""
    digest = hashlib.sha256(json.dumps(names.tolist(), ensure_ascii=False, separators=(",", ":")).encode())
    digest.update(np.asarray(offsets, dtype="<i8").tobytes())
    digest.update(np.asarray(points, dtype="<f4").tobytes())
    return digest.hexdigest()


def transform_point_segments(points: np.ndarray, offsets: np.ndarray, transforms: np.ndarray) -> np.ndarray:
    """每段使用一个刚体变换。[..., 段数, 4, 4] 转为固定点序的 [..., 点数, 3]。"""
    xyz = np.empty((*transforms.shape[:-3], len(points), 3), dtype=np.float32)
    for index, (start, end) in enumerate(pairwise(offsets)):
        pose = transforms[..., index, :, :]
        segment = points[start:end] @ pose[..., :3, :3].swapaxes(-1, -2)
        segment += pose[..., None, :3, 3]
        xyz[..., start:end, :] = segment
    return xyz


def farthest_point_indices(xyz: np.ndarray, count: int) -> np.ndarray:
    """从有限的 [N, 3] XYZ 中选出 count 个不同源索引，调用方保证 0 < count < N。"""
    from fpsample import bucket_fps_kdline_sampling

    size = len(xyz)
    indices = bucket_fps_kdline_sampling(xyz, count, h=min(5, size.bit_length() - 1), start_idx=0).astype(
        np.intp, copy=False
    )
    used = np.zeros(size, dtype=bool)
    used[indices] = True
    if np.count_nonzero(used) == count:
        return indices

    # 重合点耗尽非零距离时，QuickFPS 可能重复返回一个源索引。
    _, first = np.unique(indices, return_index=True)
    remaining = np.flatnonzero(~used)[: count - first.size]
    return np.concatenate((indices[np.sort(first)], remaining))


def _sample_surface(mesh, num_points, seed):
    """从已校验的网格按面积采样，再用 FPS 选出固定点序。"""
    candidate_count = 8 * num_points
    areas = mesh.area_faces
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(mesh.faces), candidate_count, p=areas / areas.sum())
    triangles = mesh.vertices[mesh.faces[indices]]
    # sqrt(u) 保证三角面内均匀采样。
    uv = rng.random((candidate_count, 2))
    root_u = np.sqrt(uv[:, 0])
    weights = np.column_stack((1 - root_u, root_u * (1 - uv[:, 1]), root_u * uv[:, 1]))
    dense = np.sum(triangles * weights[:, :, None], axis=1).astype(np.float32)
    return dense[farthest_point_indices(dense, num_points)]
