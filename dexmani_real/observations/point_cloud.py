import numpy as np
from dexmani_real.configs.real import XYZRGB_DIM, PointCloudConfig
from dexmani_real.geometry.camera import CameraSnapshot
from dexmani_real.geometry.cloud import radius_inliers, voxel_downsample
from dexmani_real.geometry.depth import filter_depth
from dexmani_real.geometry.projection import DepthProjection, depth_rays, transform_rays
from dexmani_real.geometry.sampling import farthest_point_indices
from dexmani_real.utils import require

class PointCloudProcessor:
    """从原生深度与校正 RGB 构建基座系点云，每行依次为 XYZ（米）和 RGB（0～1）。"""

    def __init__(
        self,
        camera: CameraSnapshot,
        config: PointCloudConfig,
        table_plane_abcd,
    ):
        self.config = config
        base_from_depth = camera.T_xarm_base_from_depth
        self.lower, self.upper = np.asarray(config.workspace, dtype=np.float32).reshape(2, 3)

        rays = depth_rays(camera.require_depth().intrinsics)
        self.rays_base = transform_rays(rays, base_from_depth[:3, :3])
        self.translation = base_from_depth[:3, 3, None, None].astype(np.float32)

        if config.remove_table:
            require(table_plane_abcd is not None, "remove_table=True requires a calibrated table plane")

            # π_d = T_base_from_depthᵀ π_base，逐帧用 Z_d 直接求有符号高度。
            plane_depth = base_from_depth.T @ table_plane_abcd
            self.table_height_per_depth = rays @ plane_depth[:3]
            self.table_offset = plane_depth[3]

        # XYZ 按列连续，RGB 按行连续。分别预热两种布局，避免首帧触发 JIT。
        self._downsample(
            np.zeros((3, 2), np.float32).T,
            np.zeros((2, 3), np.float32),
        )

    def process_projected(self, projection: DepthProjection, rectified_rgb: np.ndarray) -> np.ndarray:
        xyz, rgb = self._workspace_points(projection, rectified_rgb)
        if not len(xyz):
            return np.empty((0, XYZRGB_DIM), dtype=np.float32)

        xyz, rgb, indices = self._downsample(xyz, rgb)

        # FPS 仅依赖 XYZ，最后再按相同索引取色。
        num_points = self.config.num_points
        if len(indices) > num_points:
            sampled = farthest_point_indices(xyz.take(indices, axis=0), num_points)
            indices = indices[sampled]
        elif 0 < len(indices) < num_points:
            indices = np.resize(indices, num_points)

        return np.column_stack((xyz[indices], rgb[indices]))

    def _workspace_points(self, projection, rectified_rgb):
        depth_m = projection.native_m
        valid = filter_depth(depth_m, self.config.filter)

        if self.config.remove_table:
            # 先在深度系判定，避免基座系 XYZ 的舍入误差影响桌面边界。
            height_m = depth_m * self.table_height_per_depth
            height_m += self.table_offset
            valid &= height_m > self.config.table_margin_m

        xyz_base = self.rays_base * depth_m
        xyz_base += self.translation
        for coord, lower, upper in zip(xyz_base, self.lower, self.upper, strict=True):
            valid &= (coord >= lower) & (coord <= upper)

        depth_pixels, rgb = projection.color_samples(rectified_rgb, valid)
        xyz = xyz_base.reshape(3, -1).take(depth_pixels, axis=1).T
        return xyz, rgb

    def _downsample(self, xyz, rgb):
        filters = self.config.filter
        xyz, rgb = voxel_downsample(xyz, rgb, filters.voxel_size_m)
        inliers = radius_inliers(
            xyz,
            radius_m=filters.outlier_radius_m,
            min_neighbors=filters.outlier_min_neighbors,
            min_component_points=self.config.min_component_points,
        )
        return xyz, rgb, np.flatnonzero(inliers)
