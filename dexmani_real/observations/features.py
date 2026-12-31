from collections.abc import Mapping
import numpy as np
from dexmani_real.configs.real import HOI_NUM_POINTS, PointCloudConfig
from dexmani_real.geometry.camera import NATIVE_RGBD, CameraSnapshot
from dexmani_real.geometry.pose import eef_pose_columns, transform_points
from dexmani_real.geometry.projection import DepthProjector, color_rectification
from dexmani_real.geometry.sampling import template_sha256, transform_point_segments
from dexmani_real.kinematics import robot_model
from dexmani_real.kinematics.forward import XArm7Kinematics, XHandKinematics
from dexmani_real.observations.hand_template import load_hand_template
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.utils import require, require_value

def camera_features(fields, camera: CameraSnapshot) -> dict[str, np.ndarray]:
    values = {}
    if "camera_intrinsic" in fields:
        values["camera_intrinsic"] = camera.color.matrix().astype(np.float32).ravel()

    if "camera_extrinsic" in fields:
        base_from_color = require_value(camera.T_xarm_base_from_color, "missing camera extrinsics")
        # Raw 保存 color → base，策略使用逆变换 base → color 的 [R | t]。
        R = base_from_color[:3, :3].T
        t = -R @ base_from_color[:3, 3]
        values["camera_extrinsic"] = np.column_stack((R, t)).astype(np.float32).ravel()

    for name, vector in values.items():
        require(np.isfinite(vector).all(), f"nonfinite camera parameter: {name}")
    return values

def scene_metadata(
    scene: PointCloudConfig,
    table_plane_abcd: tuple[float, float, float, float] | None,
) -> dict:
    exclude = {"filter"} if scene.remove_table else {"filter", "table_margin_m"}
    config = scene.model_dump(mode="json", exclude=exclude)
    config["remove_table"] = scene.remove_table
    metadata: dict = {
        "xyz_unit": "m",
        "depth_geometry": NATIVE_RGBD,
        "config": config,
        **scene.filter.model_dump(mode="json"),
    }
    if scene.remove_table:
        metadata["table_plane_abcd"] = list(
            require_value(table_plane_abcd, "remove_table requires a table plane")
        )
    return metadata

def object_processing(hoi) -> dict:
    template = hoi.template
    names = template["object_names"]
    return {
        "object_names": names.tolist(),
        "template_sha256": template_sha256(template["points_local"], names, template["offsets"]),
        "tracking_config": hoi.tracking_config,
    }

class ObservationFeatures:
    def __init__(self, spec: ObservationSpec):
        self.spec = spec
        self.arm_fk = XArm7Kinematics() if spec.fk_inputs or spec.paired_taxels else None
        if "hand_qpos" in spec.fk_inputs or spec.paired_taxels:
            self.hand_fk = XHandKinematics()
            tip_ids = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in spec.fields else ()
            self.tip_count, self.frame_ids = len(tip_ids), tip_ids

            if "hand_pointcloud" in spec.fields:
                self.points, parts, self.offsets = load_hand_template(spec.runtime)
                self.hand_template_sha256 = template_sha256(self.points, parts, self.offsets)
                self.frame_ids += tuple(map(self.hand_fk.frame_id, parts.tolist()))
                self.surface_end = len(self.frame_ids)

            if "taxel_xyz" in spec.fields:
                names = robot_model.XHAND_FINGERTIP_LINK_NAMES
                self.taxel_ids = tuple(
                    self.hand_fk.frame_id(name.removesuffix("_tip") + "_link2") for name in names
                )
                if not spec.paired_taxels:
                    self.frame_ids += self.taxel_ids

                # 官方右手 T30（拇指）及 T16 坐标，按 SDK 点序存为 link2 系米。
                with np.load(robot_model.XHAND_MODEL_DIR / "xhand_taxels.npz") as points:
                    self.taxels = np.stack([points["T30"]] + [points["T16"]] * 4)

    def configure_camera(self, camera, table_plane):
        spec = self.spec
        self.processor = (
            PointCloudProcessor(camera, spec.runtime.pointcloud, table_plane) if spec.scene else None
        )
        self.projector = DepthProjector(camera) if spec.scene or spec.depth else None
        self.color = color_rectification(camera.color)

    def image(self, frame, *, keep_empty=False):
        spec = self.spec
        image = {}

        if spec.needs_rgb:
            rgb = self.color.apply(frame["rgb"])
            if spec.rgb:
                image["rgb"] = rgb

        if self.projector is None:
            return image

        # 对齐深度与点云取色共用同一帧的遮挡结果。
        projection = self.projector.project(frame["depth"], for_cloud=spec.scene)
        if spec.depth:
            image["depth"] = projection.color_counts()

        if self.processor:
            image["point_cloud"] = self.processor.process_projected(projection, rgb)
            if not keep_empty and not len(image["point_cloud"]):
                return None
        return image

    def processing_metadata(self, table_plane, *, rgb_shape) -> dict[str, dict]:
        spec, runtime = self.spec, self.spec.runtime
        metadata = {"alignment": spec.alignment_metadata()}
        if "joint_state" in spec.fields:
            metadata["joint_state"] = {"unit": "rad"}
        if "eef_pose" in spec.fields:
            metadata["eef_pose"] = {"geometry": "base_xyz_m_rot6d"}
        if "fingertip_xyz" in spec.fields:
            metadata["fingertip_xyz"] = {
                "unit": "m", "frame": "xarm_base", "links": list(robot_model.XHAND_FINGERTIP_LINK_NAMES),
            }
        if "camera_intrinsic" in spec.fields:
            metadata["camera_intrinsic"] = {"geometry": "pinhole"}
        if "camera_extrinsic" in spec.fields:
            metadata["camera_extrinsic"] = {"geometry": "color_from_xarm_base"}

        for key, channel in spec.tactile_fields.items():
            metadata[key] = {
                "sampling": "last_valid_per_finger",
                "max_age_s": runtime.hand.tactile_max_age_s,
                "calibration": "sensor_reset_then_subtract_bias",
                "unit": "N" if channel == "aggregate" else "sdk_count",
                "frame": "finger" if channel == "aggregate" else "taxel",
            }
        if spec.hand_current:
            metadata["hand_current_ma"] = {"unit": "mA", "sampling": "last_at_or_before_reference"}
        if "taxel_xyz" in spec.fields:
            metadata["taxel_xyz"] = {
                "unit": "m", "frame": "xarm_base",
                "clock": "tactile_dense_per_finger" if spec.paired_taxels else "reference",
            }

        source = "hoi_camera_sequence" if spec.hoi else "camera_sequence"
        image = {"source": source, "max_age_s": spec.image_max_age_s}
        if spec.rgb:
            metadata["rgb"] = {"size": list(rgb_shape), "geometry": "pinhole", **image}
        if spec.depth:
            metadata["depth"] = {**image, "geometry": "color_pinhole_z", "depth_geometry": NATIVE_RGBD}
        if spec.scene:
            metadata["point_cloud"] = scene_metadata(runtime.pointcloud, table_plane)
            metadata["point_cloud"]["max_age_s"] = image["max_age_s"]
        if "hand_pointcloud" in spec.fields:
            metadata["hand_pointcloud"] = {
                "num_points": len(self.points), "template_sha256": self.hand_template_sha256,
            }
        if spec.hoi:
            metadata["object_pointcloud"] = {
                "depth_geometry": NATIVE_RGBD,
                "num_points": HOI_NUM_POINTS,
                "max_age_s": runtime.execution.hoi_max_age_s,
            }

        return metadata

    def hand_samples(self, hand: np.ndarray, sequences: np.ndarray, calibration) -> dict[str, np.ndarray]:
        """按实际选中序号批量取值。先选列，避免拷贝未使用的触觉通道。"""
        rows = sequences - hand["sequence"][0]
        values = {}
        if self.spec.hand_current:
            values["hand_current_ma"] = hand["current_ma"][rows].astype(np.float32)
        for key, channel in self.spec.tactile_fields.items():
            values[key] = calibration.force(channel, hand[f"tactile_{channel}"][rows])
        return values

    def measured(self, joints: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        spec = self.spec
        result = {}
        if "joint_state" in spec.fields:
            result["joint_state"] = np.concatenate(
                (joints["arm_qpos"], joints["hand_qpos"]), axis=1, dtype=np.float32,
            )

        if spec.fk_inputs:
            assert self.arm_fk is not None
            base_from_eef = self.arm_fk.forward_batch(joints["arm_qpos"])
            if "eef_pose" in spec.fields:
                result["eef_pose"] = np.concatenate(
                    eef_pose_columns(base_from_eef), axis=1, dtype=np.float32,
                )
            if "hand_qpos" in spec.fk_inputs:
                result.update(self.hand_geometry(base_from_eef, joints["hand_qpos"]))

        if spec.paired_taxels:
            result["taxel_xyz"] = self.paired_taxel_xyz(joints["taxel_qpos"])
        return result

    def _base_from_links(self, poses, hand_qpos, frame_ids):
        assert self.arm_fk is not None
        base_from_hand = poses @ self.arm_fk.eef_from_handbase
        return base_from_hand[:, None] @ self.hand_fk.forward_batch(hand_qpos, frame_ids)

    def paired_taxel_xyz(self, qpos):
        """同一关节姿态只做一次 FK，每指按各自的触觉采样时刻取位姿。"""
        assert self.arm_fk is not None
        unique_qpos, inverse = np.unique(qpos.reshape(-1, qpos.shape[-1]), axis=0, return_inverse=True)

        base_from_eef = self.arm_fk.forward_batch(unique_qpos[:, :robot_model.ARM_DOF])
        base_from_links = self._base_from_links(
            base_from_eef,
            unique_qpos[:, robot_model.ARM_DOF:],
            self.taxel_ids,
        )

        pose_ids = inverse.reshape(qpos.shape[:2])  # [控制拍, 手指]
        finger_ids = np.arange(len(self.taxel_ids))
        return self._taxel_xyz(base_from_links[pose_ids, finger_ids])

    def _taxel_xyz(self, links):
        return transform_points(self.taxels, links).astype(np.float32)

    def hand_geometry(self, poses: np.ndarray, hand_qpos: np.ndarray) -> dict[str, np.ndarray]:
        """指尖和表面点共享一次手部 FK，保持模板点序和 SDK 手指顺序。"""
        spec = self.spec
        base_from_links = self._base_from_links(poses, hand_qpos, self.frame_ids)

        result = {}
        if self.tip_count:
            result["fingertip_xyz"] = base_from_links[:, :self.tip_count, :3, 3].astype(np.float32)

        if "hand_pointcloud" in spec.fields:
            base_from_parts = base_from_links[:, self.tip_count:self.surface_end]
            result["hand_pointcloud"] = transform_point_segments(
                self.points, self.offsets, base_from_parts,
            )

        if "taxel_xyz" in spec.fields and not spec.paired_taxels:
            result["taxel_xyz"] = self._taxel_xyz(base_from_links[:, -len(self.taxel_ids):])
        return result
