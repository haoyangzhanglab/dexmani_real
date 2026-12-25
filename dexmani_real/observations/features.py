from collections.abc import Collection, Mapping
import numpy as np
from dexmani_real import SCHEMA_VERSION
from dexmani_real.configs.real import FEEDBACK_HZ, HOI_NUM_POINTS, HOI_POINT_SHAPE, PointCloudConfig
from dexmani_real.geometry.camera import NATIVE_RGBD, DepthProjector, init_undistort_maps, pinhole_rgb
from dexmani_real.geometry.pose import EEF_POSE_DIM, encode_eef_pose
from dexmani_real.geometry.sampling import geometry_id, transform_point_segments
from dexmani_real.kinematics.forward import XArm7Kinematics, XHandKinematics
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.observations.point_cloud import PointCloudProcessor, load_hand_template
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, TACTILE_SCALE_DIVISOR
from dexmani_real.utils import positive_number, require, require_value

JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
# 原生深度可单独导出，用于检查投影。在线策略通过场景云消费深度。
VISUAL_FIELDS = ("rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud", "object_pointcloud")
OBSERVATION_FIELDS = ("joint_state", "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
POLICY_OBSERVATIONS = set(OBSERVATION_FIELDS) - {"depth"}
# 这里仅列不随图像分辨率、预处理或手模板改变的特征。
FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "joint_state": (ARM_DOF + HAND_DOF, ), "camera_intrinsic": (9, ), "camera_extrinsic": (12, ), "eef_pose": (EEF_POSE_DIM, ),
    "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3), "object_pointcloud": HOI_POINT_SHAPE,
    **{key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape for key, channel in TACTILE_CHANNEL_BY_FIELD.items()}
}

class ObservationSpec:
    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if unknown := selected.difference(OBSERVATION_FIELDS):
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        self.fields = tuple(fields)
        clouds = selected & {"point_cloud", "object_pointcloud"}
        require(len(clouds) <= 1, "场景点云和物体点云使用不同的配图时间，请分别导出")
        self.cloud_field = next(iter(clouds), None)
        self.scene, self.hoi = self.cloud_field == "point_cloud", self.cloud_field == "object_pointcloud"
        self.rgb, self.depth = "rgb" in selected, "depth" in selected
        self.needs_camera = not selected.isdisjoint(VISUAL_FIELDS)
        self.needs_extrinsics = self.cloud_field is not None or "camera_extrinsic" in selected
        self.needs_rgb = self.rgb or self.scene
        self.needs_images = self.needs_rgb or self.depth
        # 点云和成对图像使用较早的来源时间，单通道只看本通道。
        self.camera_clock: str | None = None
        if self.cloud_field or (self.rgb and self.depth):
            self.camera_clock = "timestamp_ns"
        elif self.rgb:
            self.camera_clock = "rgb_timestamp_ns"
        elif self.depth:
            self.camera_clock = "depth_timestamp_ns"

        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in selected}
        # 手部几何依赖臂和手，末端只用臂。元数据和缺帧优先级固定为臂、手、相机。
        arm_fk = ("arm_qpos", ) if "eef_pose" in selected else ()
        self.fk_inputs = JOINT_INPUTS if selected.intersection(HAND_FK_FIELDS) else arm_fk
        self.joint_inputs = JOINT_INPUTS if "joint_state" in selected else self.fk_inputs
        streams = {
            "arm": self.joint_inputs, "hand": "hand_qpos" in self.joint_inputs or self.tactile_fields, "camera": self.camera_clock
        }
        self.streams = tuple(name for name, used in streams.items() if used)

    def alignment_metadata(self, runtime) -> dict:
        """新增一种模态可能改变整组观测的参考时间，所有字段都要保留完整的对齐条件。"""
        alignment: dict = {
            "reference": "min_latest_visible", "joint_interpolation": "linear_bracket_2_periods",
            "tactile_sampling": "last_valid_per_finger", "joints": list(self.joint_inputs),
            "tactile": list(self.tactile_fields.values())
        }
        for name, hz in (("arm", runtime.arm.feedback_hz), ("hand", FEEDBACK_HZ)):
            if name in self.streams:
                alignment[f"{name}_hz"], alignment[f"{name}_max_age_s"] = hz, getattr(runtime, name).feedback_max_age_s
        if "camera" in self.streams:
            alignment.update(camera_clock=self.camera_clock, camera_hz=runtime.camera.fps, max_offset_periods=1)
            alignment["image"] = "tracked_source" if self.hoi else "nearest"
        return alignment

def scene_metadata(scene: PointCloudConfig, table_plane_abcd: tuple[float, float, float, float] | None) -> dict:
    config = scene.model_dump(mode="json", exclude={"filter"})
    metadata: dict = {"xyz_unit": "m", "depth_geometry": NATIVE_RGBD, "config": config, **scene.filter.model_dump(mode="json")}
    if scene.remove_table:
        metadata["table_plane_abcd"] = list(require_value(table_plane_abcd, "remove_table requires a table plane"))
    return metadata

def object_layout(template: Mapping[str, np.ndarray]) -> dict:  # 训练与部署共用模板的对象顺序、分段和点序。
    identity = geometry_id(template["offsets"].astype("<i8", copy=False), template["points_local"])
    return {"object_names": template["object_names"].tolist(), "template_id": identity}

def parse_object_processing(field):
    names, template = field.get("object_names"), field.get("template_id")
    require(isinstance(names, list) and names and len(set(names)) == len(names), "invalid object names")
    require(all(isinstance(n, str) and n.strip() for n in names + [template]), "invalid object template")
    config, repair = field.get("tracking_config"), field.get("repair_gaps")
    require(isinstance(config, dict) and type(repair) is bool, "invalid object tracking config")
    age = positive_number("object hold_max_age_s", field.get("hold_max_age_s"))
    settings = {"tracking_config": config, "repair_gaps": repair, "hold_max_age_s": age}
    return {"object_names": names, "template_id": template}, settings

class ObservationFeatures:
    def __init__(self, spec: ObservationSpec, runtime):
        self.runtime, self.spec = runtime, spec
        self.arm_fk = XArm7Kinematics() if spec.fk_inputs else None
        if "hand_qpos" in spec.fk_inputs:
            self.hand_fk = XHandKinematics()
            tips = self.hand_fk.fingertip_frame_ids if "fingertip_xyz" in spec.fields else ()
            self.tip_count, self.frame_ids = len(tips), tips
            if "hand_pointcloud" in spec.fields:
                self.points, self.offsets, links, self.template_id = load_hand_template(self.hand_fk, runtime)
                self.frame_ids += links

    def configure_camera(self, camera, table_plane):
        spec = self.spec
        self.processor = PointCloudProcessor(camera, self.runtime.pointcloud, table_plane) if spec.scene else None
        self.projector = DepthProjector(camera) if spec.scene or spec.depth else None
        self.maps = self.projector.maps if self.projector else init_undistort_maps(camera.color)

    def image(self, frame, *, keep_empty=False):
        spec, image = self.spec, {}
        if spec.needs_rgb:
            rgb = pinhole_rgb(frame["rgb"], self.maps)
            if spec.rgb:
                image["rgb"] = rgb
        if self.projector is None:
            return image
        projection = self.projector.project(frame["depth"])
        if spec.depth:
            image["depth"] = projection.color_counts()
        if self.processor:
            image["point_cloud"] = self.processor.process_projected(projection, rgb)
            if not keep_empty and not len(image["point_cloud"]):
                return None
        return image

    def processing_metadata(self, table_plane, *, rgb_shape) -> dict[str, dict]:
        spec, runtime = self.spec, self.runtime
        tactile = {"max_age_s": runtime.hand.tactile_max_age_s, "scale_divisor": TACTILE_SCALE_DIVISOR}
        metadata: dict[str, dict] = {k: tactile.copy() for k in spec.tactile_fields}
        source = "hoi_camera_sequence" if spec.hoi else "camera_sequence"
        image = {"source": source, "max_age_s": runtime.camera.max_frame_age_s}
        if spec.rgb:
            metadata["rgb"] = {"size": list(rgb_shape), "geometry": "pinhole", **image}
        if spec.depth:
            metadata["depth"] = {**image, "geometry": "color_pinhole_z", "depth_geometry": NATIVE_RGBD}
        if spec.scene:
            metadata["point_cloud"] = dict(scene_metadata(runtime.pointcloud, table_plane), max_age_s=image["max_age_s"])
        if "hand_pointcloud" in spec.fields:
            metadata["hand_pointcloud"] = {"num_points": len(self.points), "template_id": self.template_id}
        if spec.hoi:
            metadata["object_pointcloud"] = {
                "depth_geometry": NATIVE_RGBD, "num_points": HOI_NUM_POINTS, "max_age_s": runtime.execution.hoi_max_age_s
            }
        alignment = spec.alignment_metadata(runtime)
        return {k: dict(metadata.get(k, {}), alignment=alignment, schema_version=SCHEMA_VERSION) for k in spec.fields}

    def measured(self, joints: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        spec, result = self.spec, {}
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
        links = base_from_hand[:, None] @ self.hand_fk.forward_batch(hand_qpos, self.frame_ids)
        result = {}
        if self.tip_count:
            result["fingertip_xyz"] = links[:, :self.tip_count, :3, 3].astype(np.float32)
        if "hand_pointcloud" in spec.fields:
            result["hand_pointcloud"] = transform_point_segments(self.points, self.offsets, links[:, self.tip_count:])
        return result
