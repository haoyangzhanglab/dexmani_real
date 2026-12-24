from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from dexmani_real.configs.real import XYZRGB_DIM, PointCloudConfig, PointCloudFilter, RealConfig
from dexmani_real.geometry import sampling as mesh_sampling
from dexmani_real.geometry.camera import DepthProjection, depth_rays, transform_rays
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import reject_if, require

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"


def hand_template_path(runtime: RealConfig) -> Path:
    directory = runtime.environment.hand_template_dir
    root = HAND_TEMPLATE_DIR if directory is None else Path(directory).expanduser()
    return root / f"hand_{runtime.hand_num_points}.npz"


def load_hand_template(fk: XHandKinematics, runtime: RealConfig):
    """模板中的 link 顺序决定 FK 帧顺序，点序在所有观测中固定。"""
    path = hand_template_path(runtime)
    with np.load(path, allow_pickle=False) as template:
        points, names, offsets = template["points"], template["part_names"], template["part_offsets"]
    mesh_sampling.validate_point_segments(points, names, offsets, num_points=runtime.hand_num_points, label=str(path))
    frames = tuple(fk.model.getFrameId(name) for name in names.tolist())
    reject_if(max(frames) >= fk.model.nframes, f"Hand template names a link missing from the FK model: {path}")
    identity = mesh_sampling.geometry_id(
        np.asarray(names.tolist(), dtype="<U"), offsets.astype("<i8", copy=False), points.astype("<f4", copy=False)
    )
    return points, offsets, frames, identity


NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)


def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    near, far = config.depth_range_m
    valid = (depth_m >= near) & (depth_m <= far)

    local_min: np.ndarray = cv2.erode(np.where(valid, depth_m, np.float32(far)), NEIGHBORHOOD_KERNEL)
    local_max: np.ndarray = cv2.dilate(np.where(valid, depth_m, np.float32(near)), NEIGHBORHOOD_KERNEL)
    # 断层中远离前后表面的中间值视为飞点。稀疏邻域由下方的支持数筛除。
    edge = (local_max - local_min) > config.edge_jump_m
    band = config.edge_surface_band_m
    trusted = valid & (~edge | (np.minimum(depth_m - local_min, local_max - depth_m) <= band))
    depth = np.where(trusted, depth_m, np.nan)
    # 每对相邻像素仅比较一次，两端同时计数。
    cardinal = np.zeros_like(depth, dtype=np.uint8)
    diagonal = np.zeros_like(cardinal)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        first = np.s_[: -dy or None, max(0, -dx) : min(0, -dx) or None]
        second = np.s_[dy:, max(0, dx) : min(0, dx) or None]
        counts = diagonal if dx and dy else cardinal
        same = np.abs(depth[first] - depth[second]) <= band
        counts[first] += same
        counts[second] += same
    hits = cardinal + diagonal
    return np.where(edge, (cardinal == 4) & (hits >= config.edge_min_support), hits >= config.depth_min_support)


def voxel_downsample(points, colors, voxel_size_m):
    """按 XYZ 字典序分组，FPS 的起点和点序不随分箱实现改变。"""
    keys = np.floor(points.T / np.float32(voxel_size_m)).astype(np.int64, order="C")
    keys -= keys.min(axis=1)[:, None]
    packed = np.ravel_multi_index(keys, keys.max(axis=1) + 1)
    _, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)

    def mean(values):
        axes = [np.bincount(inverse, weights=axis) / counts for axis in values.T]
        return np.column_stack(axes).astype(np.float32)

    return mean(points), mean(colors)


def radius_inliers(points: np.ndarray, config: PointCloudConfig) -> np.ndarray:
    """先看每点邻居数，可选地去掉稠密点中仍然孤立的小连通分量。"""
    pairs = cKDTree(points, compact_nodes=False, balanced_tree=False).query_pairs(
        config.filter.outlier_radius_m, output_type="ndarray"
    )
    density_keep = np.bincount(pairs.ravel(), minlength=len(points)) >= config.filter.outlier_min_neighbors
    min_component_points = config.min_component_points
    if min_component_points is None:
        return density_keep

    # 移除低密度点的所有边后，这些点是大小为 1 的孤立分量。
    source, target = pairs.T
    keep = density_keep[source] & density_keep[target]
    edges = (source[keep], target[keep])
    graph = csr_matrix((np.ones(len(edges[0]), np.uint8), edges), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels)[labels] >= min_component_points


class PointCloudProcessor:
    def __init__(self, camera, config, table_plane_abcd):
        transform = camera.T_xarm_base_from_depth
        self.config = config
        self.lower, self.upper = np.asarray(config.workspace, dtype=np.float32).reshape(2, 3)
        rays = depth_rays(camera.require_depth().intrinsics)
        self.rays_base = transform_rays(rays, transform[:3, :3])
        self.translation = transform[:3, 3, None, None].astype(np.float32)
        if config.remove_table:
            require(table_plane_abcd is not None, "remove_table=True requires a calibrated table plane")
            plane_depth = transform.T @ table_plane_abcd
            self.table_height_per_depth, self.table_offset = rays @ plane_depth[:3], plane_depth[3]

    def process_projected(self, projection: DepthProjection, rectified_rgb: np.ndarray) -> np.ndarray:
        points, colors = self._workspace_points(projection, rectified_rgb)
        if not len(points):
            return np.empty((0, XYZRGB_DIM), dtype=np.float32)
        points, colors = voxel_downsample(points, colors, self.config.filter.voxel_size_m)
        indices = np.flatnonzero(radius_inliers(points, self.config))

        # 点序由 XYZ 决定，颜色只需按最终索引取一次。
        num_points = self.config.num_points
        if len(indices) > num_points:
            selected = mesh_sampling.farthest_point_indices(points.take(indices, axis=0), num_points)
            indices = indices[selected]
        elif 0 < len(indices) < num_points:
            indices = np.resize(indices, num_points)
        return np.column_stack((points[indices], colors[indices]))

    def _workspace_points(self, projection, rectified_rgb):
        """只保留可见且落在工作区内的点，体素分组前即可释放整帧坐标和高度图。"""
        depth_m = projection.native_m
        valid = filter_depth(depth_m, self.config.filter)
        if self.config.remove_table:
            # 桌面沿标定射线判断，保留平面距离的计算精度。
            height = depth_m * self.table_height_per_depth
            height += self.table_offset
            valid &= height > self.config.table_margin_m
        xyz = self.rays_base * depth_m
        xyz += self.translation
        for axis, lower, upper in zip(xyz, self.lower, self.upper, strict=True):
            valid &= (axis >= lower) & (axis <= upper)
        pixels, colors = projection.color_samples(rectified_rgb, valid)
        points = xyz.reshape(3, -1).take(pixels, axis=1).T
        return points, colors
