"""导出和部署共用的策略特征；FK 实例归调用方独占。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.perception.pointcloud import HOI_NUM_POINTS
from dexmani_real.geometry.camera import NATIVE_RGBD, DepthProjector, init_undistort_maps, pinhole_rgb
from dexmani_real.geometry.pose import encode_eef_pose
from dexmani_real.geometry.sampling import transform_point_segments
from dexmani_real.kinematics.forward import XArm7Kinematics, XHandKinematics
from dexmani_real.observations.hand_template import load_hand_template
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.observations.processing import scene_metadata
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.robots.xhand.feedback import TACTILE_SCALE_DIVISOR

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig


class ObservationFeatures:
    """为一组固定特征持有独立的 FK 缓冲和手部模板。"""

    def __init__(self, spec: ObservationSpec, runtime: RealConfig):
        self.runtime = runtime
        self.spec = spec
        spec.validate(runtime)
        self.arm_fk = XArm7Kinematics() if spec.fk_inputs else None
        if "hand_qpos" in spec.fk_inputs:
            self.hand_fk = XHandKinematics()
            tips = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in spec.fields else ()
            self.tip_count = len(tips)
            self.frame_ids = tips
            if "hand_pointcloud" in spec.fields:
                self.points, self.offsets, links, self.template_id = load_hand_template(
                    self.hand_fk, runtime.hand_num_points, runtime.environment.hand_template_dir
                )
                self.frame_ids += links

    def configure_camera(self, camera, table_plane):
        """固定本次采集的相机参数，场景云和深度共享投影。"""
        spec = self.spec
        self.processor = PointCloudProcessor(camera, self.runtime.pointcloud, table_plane) if spec.scene else None
        self.projector = DepthProjector(camera) if spec.scene or spec.depth else None
        self.maps = self.projector.maps if self.projector else init_undistort_maps(camera.color)

    def image(self, frame):
        """同一帧只校正和投影一次。场景为空时丢弃整组视觉特征。"""
        spec = self.spec
        image = {}
        if spec.need_rgb:
            rgb = pinhole_rgb(frame["rgb"], self.maps)
            if spec.rgb:
                image["rgb"] = rgb
        if self.projector:
            projection = self.projector.project(frame["depth"])
            if spec.depth:
                image["depth"] = projection.color_counts()
            if self.processor:
                points = self.processor.process_projected(projection, rgb)
                if not len(points):
                    return None
                image["point_cloud"] = points
        return image

    def processing_metadata(self, table_plane, *, rgb_shape=None) -> dict[str, dict]:
        """训练只保留所选字段的处理参数。"""
        spec, runtime = self.spec, self.runtime
        metadata: dict[str, dict] = {}
        if rgb_shape is not None or spec.depth:
            image = {
                "source": "hoi_camera_sequence" if spec.hoi else "camera_sequence",
                "max_age_s": float(runtime.camera.max_frame_age_s),
            }
            if rgb_shape is not None:
                metadata["rgb"] = {"size": list(rgb_shape), "geometry": "pinhole", **image}
            if spec.depth:
                metadata["depth"] = {**image, "geometry": "color_pinhole_z", "depth_geometry": NATIVE_RGBD}
        for name in spec.tactile_fields:
            metadata[name] = {"max_age_s": runtime.hand.tactile_max_age_s, "scale_divisor": TACTILE_SCALE_DIVISOR}
        if spec.scene:
            metadata["point_cloud"] = scene_metadata(runtime.pointcloud, table_plane)
            metadata["point_cloud"]["max_age_s"] = float(runtime.camera.max_frame_age_s)
        if "hand_pointcloud" in spec.fields:
            metadata["hand_pointcloud"] = {"num_points": len(self.points), "template_id": self.template_id}
        if spec.hoi:
            metadata["object_pointcloud"] = {
                "depth_geometry": NATIVE_RGBD,
                "num_points": HOI_NUM_POINTS,
                "max_age_s": runtime.execution.hoi_max_age_s,
            }

        alignment = spec.alignment_metadata(runtime)
        for name in spec.fields:
            metadata.setdefault(name, {}).update(alignment=alignment, schema_version=SCHEMA_VERSION)
        return metadata

    def measured(self, joints: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        spec = self.spec
        result = {}
        if "joint_state" in spec.fields:
            result["joint_state"] = np.concatenate((joints["arm_qpos"], joints["hand_qpos"]), axis=1, dtype=np.float32)
        if self.arm_fk is not None:
            poses = self.arm_fk.forward_batch(joints["arm_qpos"])
            if "eef_pose" in spec.fields:
                result["eef_pose"] = encode_eef_pose(poses).astype(np.float32)
            if "hand_qpos" in spec.fk_inputs:
                result.update(self.hand_geometry(poses, joints["hand_qpos"]))
        return result

    def hand_geometry(self, poses: np.ndarray, hand_qpos: np.ndarray) -> dict[str, np.ndarray]:
        """指尖和表面点共享一次手部 FK，保持模板点序和 SDK 手指顺序。"""
        spec = self.spec
        assert self.arm_fk is not None
        base_from_hand = poses @ self.arm_fk.eef_from_handbase
        if "hand_pointcloud" not in spec.fields:
            # 只需要指尖时，免去每帧五个完整的齐次矩阵及其连乘。
            points = np.array([self.hand_fk.fingertips(q) for q in hand_qpos]).reshape(-1, self.tip_count, 3)
            tips = points @ base_from_hand[:, :3, :3].swapaxes(-1, -2)
            tips += base_from_hand[:, None, :3, 3]
            return {"fingertip_xyz": tips.astype(np.float32)}

        placements = np.array([self.hand_fk.forward(q, self.frame_ids) for q in hand_qpos])
        placements = placements.reshape(-1, len(self.frame_ids), 4, 4)
        links = base_from_hand[:, None] @ placements
        result = {}
        if self.tip_count:
            result["fingertip_xyz"] = links[:, : self.tip_count, :3, 3].astype(np.float32)
        result["hand_pointcloud"] = transform_point_segments(self.points, self.offsets, links[:, self.tip_count :])
        return result
