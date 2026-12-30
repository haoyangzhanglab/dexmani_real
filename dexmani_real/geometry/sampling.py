"""场景点云与模板共用固定起点的 FPS。手部和物体模板按段保留局部坐标与点序。"""

import json
from hashlib import sha256
from itertools import pairwise
import numpy as np
from fpsample import bucket_fps_kdline_sampling
from dexmani_real.geometry.pose import transform_points
from dexmani_real.utils import reject_if, require

def _surface_counts(meshes, num_points: int, minimum: int) -> np.ndarray:
    """每个网格预留 minimum 个点，其余按表面积用最大余数法分配。"""
    areas = np.asarray([mesh.area for mesh in meshes], dtype=np.float64)
    budget = num_points - minimum * len(areas)
    quota = budget * (areas / areas.sum())
    counts = np.floor(quota).astype(np.int64)

    # 余数相同时按模板顺序分配，保证点序可复现。
    remainder_order = np.argsort(-(quota - counts), kind="stable")
    counts += minimum
    remaining = num_points - int(counts.sum())
    counts[remainder_order[:remaining]] += 1
    reject_if(np.any(counts <= 0), "Point budget leaves a surface without samples; increase num_points")
    return counts

def sample_mesh_surfaces(
    meshes,
    num_points: int,
    seeds,
    *,
    candidates_per_point: int,
    minimum: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 M 个网格的局部 XYZ [N, 3] 与分段边界 offsets [M + 1]。"""
    counts = _surface_counts(meshes, num_points, minimum)

    # trimesh 仅用于离线生成模板，在线 FPS 无需安装。
    from trimesh.sample import sample_surface

    clouds = []
    for mesh, count, seed in zip(meshes, map(int, counts), seeds, strict=True):
        samples, _ = sample_surface(mesh, candidates_per_point * count, seed=seed)
        candidates = samples.astype(np.float32)
        indices = farthest_point_indices(candidates, count)
        clouds.append(candidates[indices])

    return np.concatenate(clouds), np.r_[0, np.cumsum(counts)]

def validate_point_segments(
    points: np.ndarray,
    names: np.ndarray,
    offsets: np.ndarray,
    *,
    num_points: int,
    label: str,
) -> None:
    require(
        names.ndim == 1 and names.dtype.kind == "U" and len(set(names)) == len(names) > 0,
        f"{label}: invalid names",
    )
    require(
        points.shape == (num_points, 3) and points.dtype == np.float32 and np.isfinite(points).all(),
        f"{label}: invalid XYZ",
    )
    require(
        offsets.dtype.kind in "iu" and offsets.shape == (len(names) + 1,),
        f"{label}: invalid offsets",
    )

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
    """对 M 段局部点应用 [..., M, 4, 4] 变换，输出按模板点序排列的 [..., N, 3]。"""
    xyz = np.empty((*transforms.shape[:-3], len(points), 3), dtype=np.float32)
    for part, (start, stop) in enumerate(pairwise(offsets)):
        xyz[..., start:stop, :] = transform_points(points[start:stop], transforms[..., part, :, :])
    return xyz

def farthest_point_indices(xyz: np.ndarray, count: int) -> np.ndarray:
    """从有限的 [N, 3] XYZ 中选出 count 个不同源索引，调用方保证 0 < count < N。"""
    num_points = len(xyz)
    tree_height = min(5, num_points.bit_length() - 1)
    indices = bucket_fps_kdline_sampling(
        xyz, count, h=tree_height, start_idx=0,
    ).astype(np.intp, copy=False)

    used = np.zeros(num_points, dtype=bool)
    used[indices] = True
    if np.count_nonzero(used) == count:
        return indices

    # 重合点可能让 QuickFPS 重复选中同一索引。保留首次选中顺序，再按源点序补齐。
    _, first_hits = np.unique(indices, return_index=True)
    unique = indices[np.sort(first_hits)]
    extras = np.flatnonzero(~used)[:count - first_hits.size]
    return np.concatenate((unique, extras))
