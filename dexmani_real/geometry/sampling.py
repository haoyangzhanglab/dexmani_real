import hashlib
from itertools import pairwise

import numpy as np
from fpsample import bucket_fps_kdline_sampling

from dexmani_real.utils import reject_if, require


def geometry_id(*arrays: np.ndarray) -> str:
    """只标识可独立重算的几何数据，忽略文件封装差异。"""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


def sample_mesh_surfaces(meshes, num_points, seeds, sampling, *, minimum=0):
    """按面积分配点数，余数相同时保留输入顺序。返回各网格局部坐标和分段起点。"""
    areas = np.asarray([mesh.area for mesh in meshes], dtype=np.float64)
    quota = (num_points - minimum * len(areas)) * (areas / areas.sum())
    counts = np.floor(quota).astype(np.int64)
    order = np.argsort(-(quota - counts), kind="stable")
    counts += minimum
    counts[order[: num_points - int(counts.sum())]] += 1
    reject_if(np.any(counts <= 0), "Point budget leaves a surface without samples; increase num_points")
    from trimesh.sample import sample_surface

    clouds = []
    for mesh, count, seed in zip(meshes, counts, seeds, strict=True):
        dense, _ = sample_surface(mesh, sampling.candidates_per_point * int(count), seed=seed)
        points = dense.astype(np.float32)
        clouds.append(points[farthest_point_indices(points, int(count))])
    return np.concatenate(clouds), np.r_[0, np.cumsum(counts)]


def validate_point_segments(points, names, offsets, *, num_points, label):
    if names.ndim != 1 or names.dtype.kind != "U" or not len(names) or len(set(names)) != len(names):
        raise ValueError(f"{label}: names must be a nonempty 1-D array of unique Unicode strings")
    if points.shape != (num_points, 3) or points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError(f"{label}: points must be finite float32 values of shape ({num_points}, 3)")
    # 直接比较相邻值，避免整数差分溢出。
    require(offsets.dtype.kind in "iu" and offsets.shape == (len(names) + 1,), f"{label}: invalid offsets")
    ordered = offsets[0] == 0 and offsets[-1] == num_points and (offsets[1:] > offsets[:-1]).all()
    require(ordered, f"{label}: offsets must increase strictly from 0 to {num_points}")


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
    size = len(xyz)
    depth = min(5, size.bit_length() - 1)
    indices = bucket_fps_kdline_sampling(xyz, count, h=depth, start_idx=0).astype(np.intp, copy=False)
    used = np.zeros(size, dtype=bool)
    used[indices] = True
    if np.count_nonzero(used) == count:
        return indices
    # 重合点耗尽非零距离时，QuickFPS 可能重复返回一个源索引。
    _, first = np.unique(indices, return_index=True)
    remaining = np.flatnonzero(~used)[: count - first.size]
    return np.concatenate((indices[np.sort(first)], remaining))
