"""XYZRGB 点云的体素降采样与半径邻域筛选。XYZ 和距离阈值均以米为单位。"""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

def _voxel_keys(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """将体素坐标 floor(X / s) 编为按 XYZ 字典序递增的一维键。"""
    scaled = points.T / np.float32(voxel_size_m)
    np.floor(scaled, out=scaled)

    # 分箱后再平移负索引，避免每帧的最小坐标改变体素边界。
    ijk = scaled.astype(np.int64, order="C")
    ijk -= ijk.min(axis=1, keepdims=True)
    return np.ravel_multi_index(tuple(ijk), tuple(ijk.max(axis=1) + 1))

@njit(cache=True, nogil=True)
def _voxel_mean(values, voxel_ids, counts):
    """按输入点序用 float64 累加，避免每次相加都舍入到 float32。"""
    sums = np.zeros((len(counts), 3), dtype=np.float64)
    for i, voxel in enumerate(voxel_ids):
        for channel in range(3):
            sums[voxel, channel] += values[i, channel]

    means = np.empty((len(counts), 3), dtype=np.float32)
    for voxel, count in enumerate(counts):
        for channel in range(3):
            means[voxel, channel] = sums[voxel, channel] / count
    return means

def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """对同序的 [N, 3] XYZ 和 RGB 求体素均值。按体素键排序以固定 FPS 起点。"""
    _, voxel_ids, counts = np.unique(
        _voxel_keys(points, voxel_size_m), return_inverse=True, return_counts=True,
    )

    xyz = _voxel_mean(points, voxel_ids, counts)
    rgb = _voxel_mean(colors, voxel_ids, counts)
    return xyz, rgb

def radius_inliers(
    points: np.ndarray,
    *,
    radius_m: float,
    min_neighbors: int,
    min_component_points: int | None,
) -> np.ndarray:
    """返回 [N] 内点掩码。邻居数不含自身，连通分量只统计通过邻居数筛选的点。"""
    tree = cKDTree(points, compact_nodes=False, balanced_tree=False)

    # query_pairs 每条无向边只返回一次，两端各贡献一个邻居。
    pairs = tree.query_pairs(radius_m, output_type="ndarray")
    dense = np.bincount(pairs.ravel(), minlength=len(points)) >= min_neighbors
    if min_component_points is None:
        return dense
    return _large_components(pairs, dense, min_component_points)

@njit(cache=True)
def _root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

@njit(cache=True, nogil=True)
def _large_components(pairs, dense, minimum):
    """只合并稠密点，避免低密度区域把两个簇连在一起。"""
    parent = np.arange(len(dense))
    size = np.ones(len(dense), np.intp)

    for i, j in pairs:
        if not (dense[i] and dense[j]):
            continue

        root_i, root_j = _root(parent, i), _root(parent, j)
        if root_i == root_j:
            continue

        # 小树挂到大树，限制后续查找根节点的路径长度。
        if size[root_i] < size[root_j]:
            root_i, root_j = root_j, root_i
        parent[root_j] = root_i
        size[root_i] += size[root_j]

    return np.array([dense[i] and size[_root(parent, i)] >= minimum for i in range(len(dense))])
