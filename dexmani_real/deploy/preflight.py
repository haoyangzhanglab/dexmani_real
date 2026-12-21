"""模型加载后解析有效真机配置，在设备连接前校验。"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.configs.perception import HOI_NUM_POINTS
from dexmani_real.configs.validation import positive_number
from dexmani_real.deploy.vision import HOITrackingTask
from dexmani_real.devices.commands import COMMAND_LEASE_NS
from dexmani_real.devices.hand.feedback import HAND_STATE_DTYPE
from dexmani_real.geometry.camera import NATIVE_RGBD
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF, XHAND_FINGERTIP_LINK_NAMES
from dexmani_real.paths import PROJECT_DIR
from dexmani_real.perception.features import TACTILE_CHANNEL_BY_FIELD, check_rgb_source
from dexmani_real.perception.hoi import check_object_layout, load_hoi_task, object_layout, tracking_settings
from dexmani_real.utils.timing import same_control_period, sampling_clock_ns

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo, PolicyRuntime

    from dexmani_real.configs.real import RealConfig
    from dexmani_real.deploy.inputs import PolicyInputs

logger = logging.getLogger(__name__)


def _resolve_execution(info: PolicyInfo, execution: ExecutionConfig) -> ExecutionConfig:
    mode, future = execution.mode, info.future_steps
    if mode not in {"sync", "async", "rtc"}:
        raise ValueError("execution.mode must be sync, async or rtc")
    prefetch, cap = execution.prefetch_steps, execution.rtc_guidance_cap
    if mode == "rtc":
        if not info.supports_rtc:
            raise NotImplementedError("Policy does not support RTC")
        prefetch = 1 if prefetch is None else prefetch
        cap = 10.0 if cap is None else cap
        if type(cap) not in (int, float) or not 0 <= cap < math.inf:
            raise ValueError("rtc_guidance_cap requires a finite nonnegative value")
    elif cap is not None:
        raise ValueError("execution.rtc_guidance_cap is only used in rtc mode")

    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    if type(dt) not in (int, float) or not 1 <= dt * 1e9 < math.inf:
        raise ValueError(f"execution.control_dt_s must be finite and at least 1 ns, got {dt!r}")
    if not same_control_period(dt, info.control_dt_s):
        logger.warning("控制周期已覆盖，训练为 %g s，部署为 %g s。动作序列的实际时长会改变。", info.control_dt_s, dt)
    positive_number("execution.max_prediction_age_s", execution.max_prediction_age_s)
    steps = info.n_action_steps
    if mode == "sync":
        if prefetch is not None:
            raise ValueError("sync does not use execution.prefetch_steps")
    else:
        if future < 3:
            raise ValueError(f"{mode} requires future_steps >= 3 for prediction, execution and handoff")
        # 预取后至少留出一步动作和一拍交接，超出范围时不替实验者改值。
        maximum = min(steps, future - 2)
        if type(prefetch) is not int or not 1 <= prefetch <= maximum:
            raise ValueError(f"{mode} requires execution.prefetch_steps in [1, {maximum}], got {prefetch!r}")
    return replace(execution, control_dt_s=dt, action_steps=steps, prefetch_steps=prefetch, rtc_guidance_cap=cap)


def check_depth_geometry(fields, processing: Mapping, *, source: str) -> None:
    """点云模型、开环数据集和实时处理共用原生深度定义。"""
    for name in ("point_cloud", "object_pointcloud"):
        if name in fields:
            field = processing.get(name)
            if not isinstance(field, dict) or field.get("depth_geometry") != NATIVE_RGBD:
                raise ValueError(f"{source} {name} requires native depth geometry; re-export and retrain")


def check_policy_layout(policy: PolicyRuntime, *, frame_shapes: Mapping[str, tuple] | None = None) -> None:
    """部署和开环共用单帧布局。RGB 可缩放，场景和手部点云允许改变点数。"""
    from dexmani_policy.common.observations import FIXED_OBSERVATION_SHAPES

    info = policy.info
    control_dim = {"joint": ARM_DOF + HAND_DOF, "eef": EEF_POSE_DIM + HAND_DOF}.get(info.action_mode)
    if control_dim is None:
        raise ValueError(f"Real does not support action_mode={info.action_mode!r}; use joint or eef")
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} requires control_action_dim={control_dim}")

    fixed = {
        **FIXED_OBSERVATION_SHAPES,
        "eef_pose": (EEF_POSE_DIM,),
        "fingertip_xyz": (len(XHAND_FINGERTIP_LINK_NAMES), 3),
        "object_pointcloud": (HOI_NUM_POINTS, 3),
        **{key: HAND_STATE_DTYPE[f"tactile_{channel}"].shape for key, channel in TACTILE_CHANNEL_BY_FIELD.items()},
    }
    fields = policy.observation_shapes
    check_depth_geometry(fields, info.data_processing or {}, source="checkpoint")
    for name, expected in fixed.items():
        if name not in fields:
            continue
        declared = fields[name]
        if declared != expected:
            raise ValueError(f"{name}: checkpoint {declared}, Real {expected}")
        # EpisodeStore 已核对策略库内置的固定字段。
        if frame_shapes is not None and name not in FIXED_OBSERVATION_SHAPES and frame_shapes[name] != expected:
            raise ValueError(f"{name}: Zarr {frame_shapes[name]}, Real {expected}")
    for name, available in (("point_cloud", 6), ("hand_pointcloud", 3)):
        if name not in fields:
            continue
        if frame_shapes is not None:
            available = min(available, frame_shapes[name][-1])
        width = fields[name][-1]
        if width > available:
            raise ValueError(f"{name}: model requires {width} channels, got {available}")
    if frame_shapes is not None and "point_cloud" in fields:
        policy.check_point_count(frame_shapes["point_cloud"][0])


def resolve_deployment_config(policy: PolicyRuntime, runtime: RealConfig) -> RealConfig:
    """Policy 已确定动作步数和输出形状。这里只核对真机能提供的输入、动作布局与时序。"""
    check_policy_layout(policy)
    info = policy.info
    execution = _resolve_execution(info, runtime.execution)
    if not runtime.hand.enabled:
        raise ValueError("Dexterous policy deployment requires hand.enabled=true")
    fields = policy.observation_shapes
    hw = policy.calibrated_rgb_hw
    if hw is not None and hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={hw}, got {runtime.camera.image_shape}")
    if "object_pointcloud" in fields:
        if "point_cloud" in fields:
            raise ValueError("HOI 与 point_cloud 不支持混合输入")
        positive_number("hoi_max_age_s", execution.hoi_max_age_s)
    elif "point_cloud" in fields:
        cloud = (info.data_processing or {}).get("point_cloud")
        if not isinstance(cloud, dict) or cloud.get("xyz_unit") != "m" or not isinstance(cloud.get("config"), dict):
            raise ValueError("Real point_cloud requires data_processing.point_cloud.config and xyz_unit='m'")
        runtime.pointcloud.validate()
        policy.check_point_count(runtime.pointcloud.num_points)
    runtime.validate_robot(hand_target_hz=execution.control_hz)
    period_ns = sampling_clock_ns(execution.control_hz)
    budget_ns = runtime.hand.submission_budget_ns
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    if period_ns >= COMMAND_LEASE_NS:
        raise ValueError(f"{execution.mode} requires control_dt_s < {COMMAND_LEASE_NS / 1e9:g} s (command lease)")
    if budget_ns >= period_ns:
        raise ValueError("hand.submission_budget_s must fit inside one policy control period")
    if max_age_ns <= budget_ns:
        raise ValueError("max_prediction_age_s must leave time for hand submission")
    if execution.prefetch_steps is not None:
        if max_age_ns <= period_ns + budget_ns:
            logger.warning(
                "%s 首段最早在下一拍执行。按拍点采样时，max_prediction_age_s 需大于 %g 秒（当前 %g 秒）。"
                "缩短预取不会提前首段执行，请核对观测来源时间或改用 sync。",
                execution.mode,
                (period_ns + budget_ns) / 1e9,
                execution.max_prediction_age_s,
            )
        elif max_age_ns <= execution.prefetch_steps * period_ns + budget_ns:
            logger.warning("按预取上限等待将耗尽首步提交预算，调度器会缩短预取或保持等待新观测。")
    return replace(runtime, execution=execution)


@dataclass(frozen=True)
class VisionSetup:
    """设备启动与实验归档共用同一份预检结果。"""

    table_plane: tuple[float, float, float, float] | None
    hoi: HOITrackingTask | None
    processing: dict


def prepare_vision(inputs: PolicyInputs, task_dir: str | Path | None) -> VisionSetup:
    """只加载模型所需的标定与模板，先核对物体顺序和点数，再检查跟踪后端。"""
    runtime = inputs.runtime
    plane = runtime.load_pointcloud_plane() if inputs.scene_cloud is not None else None
    processing = inputs.features.processing_metadata(
        runtime, plane, rgb_shape=runtime.camera.image_shape if inputs.rgb_fields else None
    )
    hoi = None
    if inputs.hoi:
        if task_dir is None:
            raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
        from cordvip_geometry import TrackingConfig

        directory = Path(task_dir).expanduser().resolve()
        template, meshes, prompts = load_hoi_task(directory)
        hoi = HOITrackingTask(directory, template, meshes, prompts, runtime.hoi_tracking or TrackingConfig())
        processing["object_pointcloud"].update(
            **object_layout(template),
            tracking_config=tracking_settings(hoi.config, prompts),
            hold_max_age_s=runtime.execution.hoi_max_age_s,
            repair_gaps=False,
        )
    _check_processing(inputs.info.data_processing or {}, processing)
    if hoi is not None:
        from cordvip_geometry.tracking import check_tracking_resources

        check_tracking_resources(PROJECT_DIR, hoi.config)
    return VisionSetup(plane, hoi, processing)


def _check_processing(training: dict, actual: dict) -> None:
    """物体顺序、点数和已知的配图来源必须一致。其余差异提示字段。"""
    for name, live in actual.items():
        expected = training.get(name, {})
        if not isinstance(expected, dict):
            raise TypeError(f"invalid data_processing.{name}")
        if name == "object_pointcloud":
            check_object_layout(expected, live)
        if name == "rgb":
            check_rgb_source(expected.get("source"), live["source"])
        changed = [key for key, value in live.items() if value != expected.get(key)]
        if changed:
            detail = "。训练启用了离线回补，现场只使用当前及历史观测" if expected.get("repair_gaps") else ""
            logger.warning("%s 训练与现场处理参数不同，请核对 %s%s", name, ", ".join(changed), detail)
