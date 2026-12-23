"""模型加载后解析有效真机配置，在设备连接前校验。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from dexmani_real.configs.control import control_period_ns
from dexmani_real.configs.deploy import ExecutionConfig
from dexmani_real.devices.commands import COMMAND_LEASE_NS
from dexmani_real.perception.features import OBSERVATION_FIELDS, TACTILE_CHANNEL_BY_FIELD
from dexmani_real.perception.hoi import HOITrackingTask, object_layout
from dexmani_real.perception.policy_layout import check_policy_layout, check_processing
from dexmani_real.utils.timing import same_control_period
from dexmani_real.utils.validation import positive_number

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
        raise ValueError(f"训练周期 {info.control_dt_s:g}s 与部署周期 {dt:g}s 不一致")
    positive_number("execution.max_prediction_age_s", execution.max_prediction_age_s)
    stall = positive_number("execution.policy_stall_timeout_s", execution.policy_stall_timeout_s)
    if round(stall * 1e9) <= round(execution.max_prediction_age_s * 1e9):
        raise ValueError("policy_stall_timeout_s must exceed max_prediction_age_s")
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


def resolve_deployment_config(policy: PolicyRuntime, runtime: RealConfig) -> RealConfig:
    """Policy 已确定动作步数和输出形状。这里只核对真机能提供的输入、动作布局与时序。"""
    check_policy_layout(policy)
    info = policy.info
    execution = _resolve_execution(info, runtime.execution)
    if not runtime.hand.enabled:
        raise ValueError("Dexterous policy deployment requires hand.enabled=true")
    fields = policy.observation_shapes
    if unknown := set(fields) - OBSERVATION_FIELDS:
        raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
    if TACTILE_CHANNEL_BY_FIELD.keys() & fields.keys():
        positive_number("hand.tactile_max_age_s", runtime.hand.tactile_max_age_s)
    hw = policy.calibrated_rgb_hw
    if hw is not None and hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={hw}, got {runtime.camera.image_shape}")
    if "object_pointcloud" in fields:
        positive_number("hoi_max_age_s", execution.hoi_max_age_s)
    elif "point_cloud" in fields:
        runtime.pointcloud.validate()
        policy.check_point_count(runtime.pointcloud.num_points)
    runtime.validate_robot(hand_target_hz=execution.control_hz)
    budget_ns = runtime.hand.submission_budget_ns
    period_ns = control_period_ns(execution.control_hz, budget_ns, servo_hz=runtime.arm.servo_hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    if period_ns >= COMMAND_LEASE_NS:
        raise ValueError(f"{execution.mode} requires control_dt_s < {COMMAND_LEASE_NS / 1e9:g} s (command lease)")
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
    plane = runtime.load_pointcloud_plane() if inputs.features.scene else None
    processing = inputs.features.processing_metadata(
        runtime, plane, rgb_shape=runtime.camera.image_shape if inputs.features.rgb else None
    )
    hoi = None
    if inputs.features.hoi:
        if task_dir is None:
            raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
        hoi = HOITrackingTask(task_dir, runtime.hoi_tracking)
        processing["object_pointcloud"].update(
            **object_layout(hoi.template), **hoi.settings(runtime.execution.hoi_max_age_s)
        )
    check_processing(inputs.info, processing)
    if hoi is not None:
        hoi.check_resources()
    return VisionSetup(plane, hoi, processing)
