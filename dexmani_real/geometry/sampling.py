import json
from hashlib import sha256
from itertools import pairwise
import numpy as np
from fpsample import bucket_fps_kdline_sampling
from dexmani_real.utils import reject_if, require

def sample_mesh_surfaces(meshes, num_points, seeds, sampling, *, minimum=0):
    """按面积分配点数，余数相同时保留输入顺序。返回各网格局部坐标和分段起点。"""
    areas = np.asarray([mesh.area for mesh in meshes], dtype=np.float64)
    quota = (num_points - minimum * len(areas)) * (areas / areas.sum())
    counts = np.floor(quota).astype(np.int64)
    remainder_order = np.argsort(-(quota - counts), kind="stable")
    counts += minimum
    remaining = num_points - int(counts.sum())
    counts[remainder_order[:remaining]] += 1
    reject_if(np.any(counts <= 0), "Point budget leaves a surface without samples; increase num_points")

    # 只有生成模板需要 trimesh，在线点云采样无需加载网格依赖。
    from trimesh.sample import sample_surface

    clouds = []
    for mesh, count, seed in zip(meshes, map(int, counts), seeds, strict=True):
        samples, _ = sample_surface(mesh, sampling.candidates_per_point * count, seed=seed)
        candidates = samples.astype(np.float32)
        clouds.append(candidates[farthest_point_indices(candidates, count)])

    return np.concatenate(clouds), np.r_[0, np.cumsum(counts)]

def validate_point_segments(points, names, offsets, *, num_points, label):
    require(
        names.ndim == 1 and names.dtype.kind == "U" and len(set(names)) == len(names) > 0,
        f"{label}: invalid names",
    )
    require(
        points.shape == (num_points, 3) and points.dtype == np.float32 and np.isfinite(points).all(),
        f"{label}: invalid XYZ",
    )
    require(offsets.dtype.kind in "iu" and offsets.shape == (len(names) + 1,), f"{label}: invalid offsets")

    # 相邻比较避免无符号差分下溢。
    ordered = offsets[0] == 0 and offsets[-1] == num_points and (offsets[1:] > offsets[:-1]).all()
    require(ordered, f"{label}: offsets must increase strictly from 0 to {num_points}")

def template_sha256(points: np.ndarray, names: np.ndarray, offsets: np.ndarray) -> str:
    """按实际点序标识模板，忽略 NPZ 和 HDF5 的字符串宽度、整数类型和存储顺序。"""
    segments = json.dumps([names.tolist(), offsets.tolist()], separators=(",", ":"))
    digest = sha256(segments.encode())
    digest.update(points.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()

def transform_point_segments(points: np.ndarray, offsets: np.ndarray, transforms: np.ndarray) -> np.ndarray:
    """每段使用一个刚体变换。[..., 段数, 4, 4] 转为固定点序的 [..., 点数, 3]。"""
    xyz = np.empty((*transforms.shape[:-3], len(points), 3), dtype=np.float32)
    for part, (start, stop) in enumerate(pairwise(offsets)):
        pose = transforms[..., part, :, :]
        # 点按行排列，仅转置旋转矩阵，保留前面的批次维度。
        segment = points[start:stop] @ pose[..., :3, :3].swapaxes(-1, -2)
        segment += pose[..., None, :3, 3]
        xyz[..., start:stop, :] = segment
    return xyz

def farthest_point_indices(xyz: np.ndarray, count: int) -> np.ndarray:
    """从有限的 [N, 3] XYZ 中选出 count 个不同源索引，调用方保证 0 < count < N。"""
    size = len(xyz)
    height = min(5, size.bit_length() - 1)
    indices = bucket_fps_kdline_sampling(xyz, count, h=height, start_idx=0).astype(np.intp, copy=False)
    used = np.zeros(size, dtype=bool)
    used[indices] = True
    if np.count_nonzero(used) == count:
        return indices

    # 重合点耗尽非零距离时，QuickFPS 可能重复返回同一源索引。
    _, first_hits = np.unique(indices, return_index=True)
    unique = indices[np.sort(first_hits)]
    extras = np.flatnonzero(~used)[:count - first_hits.size]
    return np.concatenate((unique, extras))
