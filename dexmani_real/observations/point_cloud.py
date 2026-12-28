from pathlib import Path
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from dexmani_real.configs.real import XYZRGB_DIM, PointCloudConfig, PointCloudFilter, RealConfig
from dexmani_real.geometry.camera import DepthProjection, depth_rays, transform_rays
from dexmani_real.geometry.sampling import farthest_point_indices, validate_point_segments
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import reject_if, require

HAND_TEMPLATE_DIR = ASSET_DIR / "pointcloud_template" / "hand"

def hand_template_path(runtime: RealConfig) -> Path:
    directory = runtime.environment.hand_template_dir
    root = HAND_TEMPLATE_DIR if directory is None else Path(directory).expanduser()
    return root / f"hand_{runtime.hand_num_points}.npz"

def load_hand_template(fk: XHandKinematics, runtime: RealConfig):
    path = hand_template_path(runtime)
    with np.load(path, allow_pickle=False) as template:
        points, names, offsets = template["points"], template["part_names"], template["part_offsets"]
    validate_point_segments(points, names, offsets, num_points=runtime.hand_num_points, label=str(path))
    # FK 帧沿用模板的连杆顺序，保证各拍点序一致。
    frames = tuple(fk.model.getFrameId(name) for name in names.tolist())
    reject_if(max(frames) >= fk.model.nframes, f"Hand template names a link missing from the FK model: {path}")
    return points, offsets, frames

NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)

def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    near_m, far_m = config.depth_range_m
    valid = (depth_m >= near_m) & (depth_m <= far_m)

    # 用远端填充局部最小值窗口，近端填充最大值窗口，避免无效深度制造假边缘。
    local_min: np.ndarray = cv2.erode(np.where(valid, depth_m, np.float32(far_m)), NEIGHBORHOOD_KERNEL)
    local_max: np.ndarray = cv2.dilate(np.where(valid, depth_m, np.float32(near_m)), NEIGHBORHOOD_KERNEL)
    band_m = config.edge_surface_band_m
    edge = local_max - local_min > config.edge_jump_m
    on_surface = np.minimum(depth_m - local_min, local_max - depth_m) <= band_m
    filtered_m = np.where(valid & (~edge | on_surface), depth_m, np.nan)

    def count_pairs(counts, a, b):
        # 每对相邻像素只遍历一次，因此两端都要计数。
        same_surface = np.abs(filtered_m[a] - filtered_m[b]) <= band_m
        counts[a] += same_surface
        counts[b] += same_surface

    cardinal, diagonal = np.zeros((2, *filtered_m.shape), np.uint8)
    count_pairs(cardinal, np.s_[:, :-1], np.s_[:, 1:])
    count_pairs(cardinal, np.s_[:-1, :], np.s_[1:, :])
    count_pairs(diagonal, np.s_[:-1, :-1], np.s_[1:, 1:])
    count_pairs(diagonal, np.s_[:-1, 1:], np.s_[1:, :-1])

    support = cardinal + diagonal
    return np.where(
        edge,
        (cardinal == 4) & (support >= config.edge_min_support),
        support >= config.depth_min_support,
    )

def voxel_downsample(points, colors, voxel_size_m):
    # 固定 XYZ 字典序，避免体素分箱顺序改变 FPS 起点和点序。
    keys = np.floor(points.T / np.float32(voxel_size_m)).astype(np.int64, order="C")
    keys -= keys.min(axis=1, keepdims=True)
    packed = np.ravel_multi_index(keys, keys.max(axis=1) + 1)
    _, voxel_ids, counts = np.unique(packed, return_inverse=True, return_counts=True)

    def mean(values):
        return np.column_stack([np.bincount(voxel_ids, weights=axis) / counts for axis in values.T]).astype(np.float32)

    return mean(points), mean(colors)

def radius_inliers(points: np.ndarray, config: PointCloudConfig) -> np.ndarray:
    """先看每点邻居数，可选地去掉稠密点中仍然孤立的小连通分量。"""
    tree = cKDTree(points, compact_nodes=False, balanced_tree=False)
    pairs = tree.query_pairs(config.filter.outlier_radius_m, output_type="ndarray")
    dense = np.bincount(pairs.ravel(), minlength=len(points)) >= config.filter.outlier_min_neighbors
    if (min_component_points := config.min_component_points) is None:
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
            indices = indices[farthest_point_indices(points.take(indices, axis=0), num_points)]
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
