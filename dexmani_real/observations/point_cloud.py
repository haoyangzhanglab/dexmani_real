import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from dexmani_real.configs.real import XYZRGB_DIM, PointCloudConfig
from dexmani_real.geometry.depth import filter_depth
from dexmani_real.geometry.projection import DepthProjection, depth_rays, transform_rays
from dexmani_real.geometry.sampling import farthest_point_indices
from dexmani_real.utils import require

def voxel_downsample(points, colors, voxel_size_m):
    # 固定 XYZ 字典序，避免体素分箱顺序改变 FPS 起点和点序。
    keys = points.T / np.float32(voxel_size_m)
    np.floor(keys, out=keys)
    keys = keys.astype(np.int64, order="C")
    keys -= keys.min(axis=1, keepdims=True)
    packed = np.ravel_multi_index(keys, keys.max(axis=1) + 1)
    _, voxel_ids, counts = np.unique(packed, return_inverse=True, return_counts=True)

    def mean(values):
        means = [np.bincount(voxel_ids, weights=axis) / counts for axis in values.T]
        return np.stack(means, axis=1, dtype=np.float32)

    return mean(points), mean(colors)

def radius_inliers(points: np.ndarray, config: PointCloudConfig) -> np.ndarray:
    """先看每点邻居数，可选地去掉稠密点中仍然孤立的小连通分量。"""
    tree = cKDTree(points, compact_nodes=False, balanced_tree=False)
    pairs = tree.query_pairs(config.filter.outlier_radius_m, output_type="ndarray")
    dense = np.bincount(pairs.ravel(), minlength=len(points)) >= config.filter.outlier_min_neighbors
    min_component_points = config.min_component_points
    if min_component_points is None:
        return dense

    # 移除低密度点的所有边后，这些点是大小为 1 的孤立分量。
    source, target = pairs.T
    keep = dense[source] & dense[target]
    edges = (source[keep], target[keep])
    graph = csr_matrix((np.ones(len(edges[0]), np.uint8), edges), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels)[labels] >= min_component_points

class PointCloudProcessor:
    def __init__(self, camera, config, table_plane_abcd):
        self.config = config
        base_from_depth = camera.T_xarm_base_from_depth
        self.lower, self.upper = np.asarray(config.workspace, dtype=np.float32).reshape(2, 3)

        rays = depth_rays(camera.depth.intrinsics)
        self.rays_base = transform_rays(rays, base_from_depth[:3, :3])
        self.translation = base_from_depth[:3, 3, None, None].astype(np.float32)

        if config.remove_table:
            require(table_plane_abcd is not None, "remove_table=True requires a calibrated table plane")
            plane_depth = base_from_depth.T @ table_plane_abcd
            self.table_height_per_depth = rays @ plane_depth[:3]
            self.table_offset = plane_depth[3]

        # 首帧受观测时效约束，在初始化时编译邻域统计。
        filter_depth(np.zeros((1, 1), dtype=np.float32), config.filter)

    def process_projected(self, projection: DepthProjection, rectified_rgb: np.ndarray) -> np.ndarray:
        points, colors = self._workspace_points(projection, rectified_rgb)
        if not len(points):
            return np.empty((0, XYZRGB_DIM), dtype=np.float32)

        points, colors = voxel_downsample(points, colors, self.config.filter.voxel_size_m)
        indices = np.flatnonzero(radius_inliers(points, self.config))

        # 点序由 XYZ 决定，颜色只需按最终索引取一次。
        num_points = self.config.num_points
        if len(indices) > num_points:
            sampled = farthest_point_indices(points.take(indices, axis=0), num_points)
            indices = indices[sampled]
        elif 0 < len(indices) < num_points:
            indices = np.resize(indices, num_points)
        return np.column_stack((points[indices], colors[indices]))

    def _workspace_points(self, projection, rectified_rgb):
        depth_m = projection.native_m
        valid = filter_depth(depth_m, self.config.filter)
        if self.config.remove_table:
            # 在深度相机系计算点相对桌面的有符号高度，减少坐标变换的舍入误差。
            height_m = depth_m * self.table_height_per_depth
            height_m += self.table_offset
            valid &= height_m > self.config.table_margin_m

        xyz_base = self.rays_base * depth_m
        xyz_base += self.translation
        for axis, lower, upper in zip(xyz_base, self.lower, self.upper, strict=True):
            valid &= (axis >= lower) & (axis <= upper)

        depth_pixels, colors = projection.color_samples(rectified_rgb, valid)
        return xyz_base.reshape(3, -1).take(depth_pixels, axis=1).T, colors
