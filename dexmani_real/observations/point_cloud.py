"""原生 RGB-D 到 xArm 基座系的 float32[N,6] XYZRGB；无有效点时返回 (0,6)。"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import XYZRGB_DIM, PointCloudConfig, PointCloudFilter, RealConfig
from dexmani_real.geometry.camera import DepthProjection, depth_rays, transform_rays
from dexmani_real.geometry.sampling import (
    farthest_point_indices,
    geometry_id,
    sample_mesh_surfaces,
    validate_point_segments,
)
from dexmani_real.kinematics.forward import XHandKinematics
from dexmani_real.kinematics.robot_model import XHAND_RIGHT_URDF_PATH
from dexmani_real.paths import ASSET_DIR
from dexmani_real.utils import require
from dexmani_real.utils.io import atomic_file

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
    validate_point_segments(points, names, offsets, num_points=runtime.hand_num_points, label=str(path))
    frames = tuple(fk.model.getFrameId(name) for name in names.tolist())
    if max(frames) >= fk.model.nframes:
        raise ValueError(f"Hand template names a link missing from the FK model: {path}")
    identity = geometry_id(
        np.asarray(names.tolist(), dtype="<U"), offsets.astype("<i8", copy=False), points.astype("<f4", copy=False)
    )
    return points, offsets, frames, identity


def generate_hand_template(runtime: RealConfig, *, overwrite: bool) -> Path:
    import trimesh

    path = hand_template_path(runtime)
    sampling = runtime.template_sampling
    if path.exists() and not overwrite:
        raise FileExistsError(f"Hand template already exists: {path}; use --overwrite to regenerate")
    meshes, names = [], []
    for link in ET.parse(XHAND_RIGHT_URDF_PATH).findall("link[visual]"):
        (visual,) = link.findall("visual")
        mesh_tag = visual.find("geometry/mesh")
        if mesh_tag is None:
            raise ValueError(f"Hand visual requires a mesh: {link.attrib['name']}")
        mesh = trimesh.load_mesh(XHAND_RIGHT_URDF_PATH.parent / mesh_tag.attrib["filename"], process=False)
        origin = visual.find("origin")
        pose = origin.attrib if origin is not None else {}
        transform = trimesh.transformations.compose_matrix(
            scale=np.fromstring(mesh_tag.get("scale", "1 1 1"), sep=" "),
            angles=np.fromstring(pose.get("rpy", "0 0 0"), sep=" "),
            translate=np.fromstring(pose.get("xyz", "0 0 0"), sep=" "),
        )
        mesh.apply_transform(transform)
        if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.area) or mesh.area <= 0:
            raise ValueError(f"Invalid hand visual mesh: {link.attrib['name']}")
        # 默认与仿真一致，剔除辅助标记并保留 bend links。
        if mesh.area < sampling.hand_min_area_m2:
            continue
        meshes.append(mesh)
        names.append(link.attrib["name"])
    require(meshes, f"No hand visual surfaces in {XHAND_RIGHT_URDF_PATH}")

    points, offsets = sample_mesh_surfaces(
        meshes,
        runtime.hand_num_points,
        seeds=range(sampling.seed, sampling.seed + len(meshes)),
        candidates_per_point=sampling.candidates_per_point,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path, "wb", overwrite=overwrite) as stream:
        np.savez_compressed(stream, points=points, part_names=np.asarray(names), part_offsets=offsets)
    return path


NEIGHBORHOOD_KERNEL = np.ones((3, 3), dtype=np.uint8)


def filter_depth(depth_m: np.ndarray, config: PointCloudFilter) -> np.ndarray:
    import cv2

    near, far = config.depth_range_m
    valid = (depth_m >= near) & (depth_m <= far)

    def masked_depth(mask, fill):
        # OpenCV 以单字节非零值作掩码。使用独立的连续输出，保留输入深度的精度。
        return cv2.copyTo(depth_m, mask.view(np.uint8), np.full_like(depth_m, fill, order="C"))

    # 用量程两端填充无效像素，取 3×3 邻域内有效深度的极值。
    local_min: np.ndarray = cv2.erode(masked_depth(valid, far), NEIGHBORHOOD_KERNEL)
    local_max: np.ndarray = cv2.dilate(masked_depth(valid, near), NEIGHBORHOOD_KERNEL)
    # 断层中远离前后表面的中间值视为飞点。稀疏邻域由下方的支持数筛除。
    edge = (local_max - local_min) > config.edge_jump_m
    trusted = valid & (
        ~edge
        | (depth_m - local_min <= config.edge_surface_band_m)
        | (local_max - depth_m <= config.edge_surface_band_m)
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
        same_surface = cv2.absdiff(depth[first], depth[second]) <= config.edge_surface_band_m
        counts[first] += same_surface
        counts[second] += same_surface
    support_count += cardinal_count
    return np.where(
        edge,
        (cardinal_count == 4) & (support_count >= config.edge_min_support),
        support_count >= config.depth_min_support,
    )


def _voxel_groups(points: np.ndarray, voxel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """按 XYZ 字典序编号，保证不同场景密度下 FPS 的起点和点序一致。"""
    keys = np.floor(points.T / np.float32(voxel_size_m)).astype(np.int64, order="C")
    keys -= keys.min(axis=1)[:, None]
    packed = np.ravel_multi_index(keys, keys.max(axis=1) + 1)
    size = int(packed.max()) + 1
    # 稀疏场景不能按整个空间分配内存。查找表至多占一份 float32 坐标的大小。
    if size > keys.size or size > np.iinfo(np.int32).max:
        _, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
        return inverse, counts

    # 占用标记的前缀和正好是从 1 开始的体素编号，无需对每个点排序。
    labels = np.zeros(size, dtype=np.int32)
    labels[packed] = 1
    np.cumsum(labels, dtype=np.int32, out=labels)
    inverse = labels[packed].astype(np.intp)
    inverse -= 1
    return inverse, np.bincount(inverse)


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """每个体素的坐标和颜色使用同一组原始像素求均值。"""
    inverse, counts = _voxel_groups(points, voxel_size_m)

    def mean(values):
        axes = [np.bincount(inverse, weights=axis) / counts for axis in values.T]
        return np.column_stack(axes).astype(np.float32)

    return mean(points), mean(colors)


def radius_inliers(points: np.ndarray, config: PointCloudConfig) -> np.ndarray:
    """先看每点邻居数，可选地去掉稠密点中仍然孤立的小连通分量。"""
    from scipy.spatial import cKDTree

    pairs = cKDTree(points, compact_nodes=False, balanced_tree=False).query_pairs(
        config.filter.outlier_radius_m, output_type="ndarray"
    )
    density_keep = np.bincount(pairs.ravel(), minlength=len(points)) >= config.filter.outlier_min_neighbors
    min_component_points = config.min_component_points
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
            self.table_height_per_depth = rays @ plane_depth[:3]
            self.table_offset = plane_depth[3]

    def process_projected(self, projection: DepthProjection, rectified_rgb: np.ndarray) -> np.ndarray:
        points, colors = self._workspace_points(projection, rectified_rgb)
        if not len(points):
            return np.empty((0, XYZRGB_DIM), dtype=np.float32)
        points, colors = voxel_downsample(points, colors, self.config.filter.voxel_size_m)
        indices = np.flatnonzero(radius_inliers(points, self.config))

        # 点序由 XYZ 决定，颜色只需按最终索引取一次。
        num_points = self.config.num_points
        if len(indices) > num_points:
            selected = farthest_point_indices(points.take(indices, axis=0), num_points)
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
