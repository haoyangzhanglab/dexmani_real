"""训练、部署和命令行预览共享的字段、采样时钟与输入布局。"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

from dexmani_real.configs.devices.xhand import FEEDBACK_HZ
from dexmani_real.configs.perception.pointcloud import HOI_POINT_SHAPE
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.kinematics.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.observations.hand_template import hand_template_path
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.utils.timing import sampling_period_ns
from dexmani_real.utils.validation import positive_number

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig

JOINT_INPUTS = ("arm_qpos", "hand_qpos")
HAND_FK_FIELDS = ("fingertip_xyz", "hand_pointcloud")
CAMERA_CLOCKS = {
    "rgb": "rgb_timestamp_ns",
    "depth": "depth_timestamp_ns",
    "point_cloud": "timestamp_ns",
    "object_pointcloud": "timestamp_ns",
}
TACTILE_CHANNEL_BY_FIELD = {"finger_tactile_force": "aggregate", "taxel_tactile_force": "dense"}
ALIGNMENT_RULES = {
    "reference": "min_latest_visible",
    "joint_interpolation": "linear_bracket_2_periods",
    "tactile_sampling": "last_valid_per_finger",
}
# 原生深度可单独导出，用于检查投影。在线策略通过场景云消费深度。
VISUAL_FIELDS = ("rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud", "object_pointcloud")
OBSERVATION_FIELDS = ("joint_state", "eef_pose", *HAND_FK_FIELDS, *TACTILE_CHANNEL_BY_FIELD, *VISUAL_FIELDS)
POLICY_OBSERVATIONS = set(OBSERVATION_FIELDS) - {"depth"}
# 这里仅列不随图像分辨率、预处理或手模板改变的特征。
FIXED_OBSERVATION_SHAPES: dict[str, tuple[int, ...]] = {
    "joint_state": (ARM_DOF + HAND_DOF,),
    "camera_intrinsic": (9,),
    "camera_extrinsic": (12,),
    "eef_pose": (EEF_POSE_DIM,),
    "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
    "object_pointcloud": HOI_POINT_SHAPE,
    **{key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape for key, channel in TACTILE_CHANNEL_BY_FIELD.items()},
}


def hand_pointcloud_shape(spec: object) -> tuple[int, int]:
    """每帧按模板点序输出 XYZ，点数由本次实验的手模板决定。"""
    count = spec.get("num_points") if isinstance(spec, dict) else None
    if type(count) is not int or count <= 0:
        raise ValueError("hand_pointcloud requires a positive integer num_points")
    return count, 3


class ObservationSpec:
    """给定观测字段，确定对齐所需的原始样本。无需打开设备、标定、模板或运动学模型。"""

    def __init__(self, fields: Collection[str]):
        selected = set(fields)
        if unknown := selected.difference(OBSERVATION_FIELDS):
            raise ValueError(f"unknown observation fields: {sorted(unknown)}")
        self.hoi = "object_pointcloud" in selected
        self.scene = "point_cloud" in selected
        if self.hoi and self.scene:
            raise ValueError("场景点云和物体点云使用不同的配图时间，请分别导出")
        self.fields = tuple(fields)
        self.rgb = "rgb" in fields
        self.depth = "depth" in fields
        self.cloud_field = "object_pointcloud" if self.hoi else "point_cloud" if self.scene else None
        self.need_rgb = self.rgb or self.scene
        self.tactile_fields = {name: channel for name, channel in TACTILE_CHANNEL_BY_FIELD.items() if name in fields}
        # 只请求实测关节时无需创建 FK。手部几何还依赖机械臂末端位姿。
        self.fk_inputs: tuple[str, ...] = ()
        if selected.intersection(HAND_FK_FIELDS):
            self.fk_inputs = JOINT_INPUTS
        elif "eef_pose" in selected:
            self.fk_inputs = ("arm_qpos",)
        self.joint_inputs = JOINT_INPUTS if "joint_state" in selected else self.fk_inputs
        # 同时缺多路数据时，拒绝原因也应能跨进程复现。
        streams = [key.removesuffix("_qpos") for key in self.joint_inputs]
        if self.tactile_fields and "hand" not in streams:
            streams.append("hand")
        # 同时依赖两路图像时按较早的通道时钟配对，常量内外参不引入相机流。
        clocks = {CAMERA_CLOCKS[name] for name in fields if name in CAMERA_CLOCKS}
        self.camera_clock = "timestamp_ns" if len(clocks) > 1 else next(iter(clocks), None)
        if self.camera_clock:
            streams.append("camera")
        self.streams = tuple(streams)
        self.use_camera_age = self.rgb or self.depth or self.scene

    def validate(self, runtime: RealConfig) -> tuple[str, ...]:
        """只校验参与本次计算的配置，返回对应的参数名供实验预览使用。"""
        sections: list[str] = []
        if "arm" in self.streams:
            sampling_period_ns(runtime.arm.feedback_hz, name="arm.feedback_hz")
            positive_number("arm.feedback_max_age_s", runtime.arm.feedback_max_age_s)
            sections.extend(("arm.feedback_hz", "arm.feedback_max_age_s"))
        if "hand" in self.streams:
            positive_number("hand.feedback_max_age_s", runtime.hand.feedback_max_age_s)
            sections.append("hand.feedback_max_age_s")
        if self.tactile_fields:
            positive_number("hand.tactile_max_age_s", runtime.hand.tactile_max_age_s)
            sections.append("hand.tactile_max_age_s")
        if "hand_pointcloud" in self.fields:
            hand_template_path(runtime.hand_num_points, runtime.environment.hand_template_dir)
            sections.extend(("hand_num_points", "environment.hand_template_dir"))
        if self.scene:
            runtime.pointcloud.validate()
            sections.append("pointcloud")
        if self.hoi:
            positive_number("execution.hoi_max_age_s", runtime.execution.hoi_max_age_s)
            sections.append("execution.hoi_max_age_s")
        if self.camera_clock:
            sampling_period_ns(runtime.camera.fps, name="camera.fps")
            sections.append("camera.fps")
        if self.use_camera_age:
            positive_number("camera.max_frame_age_s", runtime.camera.max_frame_age_s)
            sections.append("camera.max_frame_age_s")
        return tuple(sections)

    def alignment_metadata(self, runtime: RealConfig) -> dict:
        """新增一种模态可能改变整组观测的参考时间，所有字段都要保留完整的对齐条件。"""
        alignment: dict = {
            **ALIGNMENT_RULES,
            "joints": list(self.joint_inputs),
            "tactile": list(self.tactile_fields.values()),
        }
        if "arm" in self.streams:
            alignment["arm_hz"] = runtime.arm.feedback_hz
            alignment["arm_max_age_s"] = runtime.arm.feedback_max_age_s
        if "hand" in self.streams:
            alignment["hand_hz"] = FEEDBACK_HZ
            alignment["hand_max_age_s"] = runtime.hand.feedback_max_age_s
        if "camera" in self.streams:
            alignment.update(
                camera_clock=self.camera_clock,
                camera_hz=runtime.camera.fps,
                image="tracked_source" if self.hoi else "nearest",
                max_offset_periods=1,
            )
        return alignment
