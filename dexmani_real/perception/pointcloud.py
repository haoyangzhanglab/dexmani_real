"""对齐 RGB-D 到 xArm 基座系的 float32[N,6] XYZRGB；无有效点时返回 (0,6)。"""

from collections.abc import Collection
from dataclasses import asdict
from typing import Any

import numpy as np

from dexmani_real.config.perception import HOI_NUM_POINTS, HandCloudConfig, PointCloudConfig
from dexmani_real.geometry.camera import CameraSnapshot, depth_rays
from dexmani_real.geometry.sampling import farthest_point_indices

DEPTH_RANGE_M = (0.30, 1.50)
NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)
EDGE_JUMP_M = 0.030
EDGE_SURFACE_BAND_M = 0.008
DEPTH_MIN_SUPPORT = 2
EDGE_MIN_SUPPORT = 5
VOXEL_SIZE_M = 0.005
OUTLIER_RADIUS_M = 0.012
OUTLIER_MIN_NEIGHBORS = 6


def filter_depth(depth_m: np.ndarray) -> np.ndarray:
    import cv2

    near, far = DEPTH_RANGE_M
    valid = (depth_m >= near) & (depth_m <= far)

    def masked_depth(mask, fill):
        # OpenCV 以单字节非零值作掩码。使用独立的连续输出，保留输入深度的精度。
        return cv2.copyTo(depth_m, mask.view(np.uint8), np.full_like(depth_m, fill, order="C"))

    # 用量程两端填充无效像素，取 3×3 邻域内有效深度的极值。
    local_min: np.ndarray = cv2.erode(masked_depth(valid, far), NEIGHBORHOOD_KERNEL)
    local_max: np.ndarray = cv2.dilate(masked_depth(valid, near), NEIGHBORHOOD_KERNEL)
    # 断层中远离前后表面的中间值视为飞点。稀疏邻域由下方的支持数筛除。
    edge = (local_max - local_min) > EDGE_JUMP_M
    trusted = valid & (
        ~edge | (depth_m - local_min <= EDGE_SURFACE_BAND_M) | (local_max - depth_m <= EDGE_SURFACE_BAND_M)
    )

    # NaN 不支持任何邻点。每对像素只比较一次，分别累加到两端。
    depth = masked_depth(trusted, np.nan)
    support_count = np.zeros(depth_m.shape, dtype=np.uint8)
    cardinal_count = np.zeros(depth_m.shape, dtype=np.uint8)
    for first, second, counts in (
        (np.s_[:, :-1], np.s_[:, 1:], cardinal_count),
        (np.s_[:-1, :], np.s_[1:, :], cardinal_count),
        (np.s_[:-1, :-1], np.s_[1:, 1:], support_count),
        (np.s_[:-1, 1:], np.s_[1:, :-1], support_count),
    ):
        if not depth[first].size:
            continue
        same_surface = cv2.absdiff(depth[first], depth[second]) <= EDGE_SURFACE_BAND_M
        counts[first] += same_surface
        counts[second] += same_surface
    support_count += cardinal_count
    return np.where(
        edge, (cardinal_count == 4) & (support_count >= EDGE_MIN_SUPPORT), support_count >= DEPTH_MIN_SUPPORT
    )


def voxel_downsample(points: np.ndarray, colors: np.ndarray):
    # 每个坐标轴连续存放，减少逐轴归约的跨步访存。
    keys = np.floor(points.T / np.float32(VOXEL_SIZE_M)).astype(np.int64, order="C")
    keys -= keys.min(axis=1)[:, None]
    packed = np.ravel_multi_index(keys, keys.max(axis=1) + 1)
    _, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)

    def mean(values):
        axes = [np.bincount(inverse, weights=axis) / counts for axis in values.T]
        return np.column_stack(axes).astype(np.float32)

    return mean(points), mean(colors)


def radius_inliers(points: np.ndarray, min_component_points: int | None) -> np.ndarray:
    """先看每点邻居数，可选地去掉稠密点中仍然孤立的小连通分量。"""
    from scipy.spatial import cKDTree

    pairs = cKDTree(points, compact_nodes=False, balanced_tree=False).query_pairs(
        OUTLIER_RADIUS_M, output_type="ndarray"
    )
    density_keep = np.bincount(pairs.ravel(), minlength=len(points)) >= OUTLIER_MIN_NEIGHBORS
    if min_component_points is None:
        return density_keep

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    # 移除低密度点的所有边后，这些点是大小为 1 的孤立分量。
    source, target = pairs.T
    keep = density_keep[source] & density_keep[target]
    edges = (source[keep], target[keep])
    graph = csr_matrix((np.ones(len(edges[0]), np.uint8), edges), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels)[labels] >= min_component_points


class PointCloudProcessor:
    """入口负责校验点云配置、归一化桌面平面。每台相机只预计算自己的投影参数。"""

    def __init__(
        self,
        camera: CameraSnapshot,
        config: PointCloudConfig,
        table_plane_abcd: tuple[float, float, float, float] | None,
    ):
        transform = camera.T_xarm_base_from_color
        if transform is None or camera.depth_scale_m is None:
            raise ValueError("pointcloud requires camera extrinsics and a depth scale")
        self.config = config
        self.depth_scale = np.float32(camera.depth_scale_m)
        self.lower, self.upper = np.asarray(config.workspace, dtype=np.float32).reshape(2, 3)
        rays = depth_rays(camera.color)
        # [3, H, W] 让各轴在内存中连续，裁剪和取点共用同一次投影。
        rotated = rays @ transform[:3, :3].T
        self.rays_base = np.ascontiguousarray(np.moveaxis(rotated, -1, 0), dtype=np.float32)
        self.translation = transform[:3, 3, None, None].astype(np.float32)
        if config.remove_table:
            if table_plane_abcd is None:
                raise ValueError("remove_table=True requires a calibrated table plane")
            plane_color = transform.T @ table_plane_abcd
            self.table_height_per_depth = rays @ plane_color[:3]
            self.table_offset = plane_color[3]

    def process(self, depth_raw: np.ndarray, color: np.ndarray) -> np.ndarray:
        """由对齐的 RGB-D 生成基座系 XYZRGB，点数不足时按原顺序循环补齐。"""
        depth_m = np.multiply(depth_raw, self.depth_scale, dtype=np.float32)
        valid = filter_depth(depth_m)
        if self.config.remove_table:
            # 桌面沿标定射线判断，保留平面距离的计算精度。
            height = depth_m * self.table_height_per_depth
            height += self.table_offset
            valid &= height > self.config.table_margin_m
        xyz = self.rays_base * depth_m
        xyz += self.translation
        for axis, lower, upper in zip(xyz, self.lower, self.upper):
            valid &= (axis >= lower) & (axis <= upper)
        pixels = np.flatnonzero(valid)
        if not len(pixels):
            return np.empty((0, 6), dtype=np.float32)
        points = xyz.reshape(3, -1).take(pixels, axis=1).T
        colors = np.divide(color.reshape(-1, 3).take(pixels, axis=0), 255.0, dtype=np.float32)
        points, colors = voxel_downsample(points, colors)
        indices = np.flatnonzero(radius_inliers(points, self.config.min_component_points))

        # 点序由 XYZ 决定，颜色只需按最终索引取一次。
        num_points = self.config.num_points
        if len(indices) > num_points:
            selected = farthest_point_indices(points.take(indices, axis=0), num_points)
            indices = indices[selected]
        elif 0 < len(indices) < num_points:
            indices = np.resize(indices, num_points)
        return np.column_stack((points[indices], colors[indices]))


def pointcloud_metadata(
    fields: Collection[str],
    scene: PointCloudConfig,
    hand: HandCloudConfig,
    table_plane_abcd: tuple[float, float, float, float] | None,
) -> dict[str, dict[str, Any]]:
    """导出和部署共用的实际点云配置及固定滤波参数。"""
    metadata: dict[str, dict[str, Any]] = {}
    if "object_pointcloud" in fields:
        metadata["object_pointcloud"] = {"num_points": HOI_NUM_POINTS}
    if "hand_pointcloud" in fields:
        metadata["hand_pointcloud"] = {"num_points": hand.num_points}
    if "point_cloud" not in fields:
        return metadata
    config = asdict(scene)
    config["workspace"] = list(scene.workspace)
    metadata["point_cloud"] = {
        "xyz_unit": "m",
        "config": config,
        "depth_range_m": list(DEPTH_RANGE_M),
        "edge_jump_m": EDGE_JUMP_M,
        "edge_surface_band_m": EDGE_SURFACE_BAND_M,
        "depth_min_support": DEPTH_MIN_SUPPORT,
        "edge_min_support": EDGE_MIN_SUPPORT,
        "voxel_size_m": VOXEL_SIZE_M,
        "outlier_radius_m": OUTLIER_RADIUS_M,
        "outlier_min_neighbors": OUTLIER_MIN_NEIGHBORS,
    }
    if scene.remove_table:
        if table_plane_abcd is None:
            raise ValueError("remove_table requires a table plane")
        metadata["point_cloud"]["table_plane_abcd"] = list(table_plane_abcd)
    return metadata
