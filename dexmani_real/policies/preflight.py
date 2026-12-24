"""模型加载后解析有效真机配置，在设备连接前校验。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from dexmani_real.actions import ACTION_BY_MODE, ACTION_DIMS, action_metadata
from dexmani_real.configs.real import RTC_PRESET, XYZRGB_DIM, ExecutionConfig
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations import spec
from dexmani_real.observations.spec import POLICY_OBSERVATIONS, check_observation_processing, object_layout
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.utils.timing import control_period_ns, same_control_period

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo, PolicyRuntime

    from dexmani_real.configs.real import RealConfig
    from dexmani_real.policies.inputs import PolicyInputs


def check_policy_layout(policy: PolicyRuntime) -> None:
    info = policy.info
    key = ACTION_BY_MODE.get(info.action_mode)
    if key is None:
        raise ValueError(f"Real does not support action_mode={info.action_mode!r}; use joint or eef")
    control_dim = ACTION_DIMS[key]
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} requires control_action_dim={control_dim}")

    training = info.data_processing
    if policy.action_key != key or not isinstance(training, dict) or training.get(key) != action_metadata(key):
        raise ValueError(f"{key} 的动作定义或提交确认条件不符，请重新导出、训练")
    fixed = spec.FIXED_OBSERVATION_SHAPES.copy()
    fields = policy.observation_shapes
    if "hand_pointcloud" in fields:
        fixed["hand_pointcloud"] = spec.hand_pointcloud_shape(training.get("hand_pointcloud"))
    for name, expected in fixed.items():
        if name not in fields:
            continue
        declared = fields[name]
        if declared != expected:
            raise ValueError(f"{name}: checkpoint {declared}, Real {expected}")
    if "point_cloud" in fields:
        shape = fields["point_cloud"]
        if len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM):
            raise ValueError(f"point_cloud: expected (N, 3) XYZ or (N, {XYZRGB_DIM}) XYZRGB, got {shape}")


logger = logging.getLogger(__name__)


def _resolve_execution(info: PolicyInfo, execution: ExecutionConfig) -> ExecutionConfig:
    mode = execution.mode
    prefetch, cap = execution.prefetch_steps, execution.rtc_guidance_cap
    if mode == "rtc":
        if not info.supports_rtc:
            raise NotImplementedError("Policy does not support RTC")
        prefetch = RTC_PRESET.prefetch_steps if prefetch is None else prefetch
        cap = RTC_PRESET.rtc_guidance_cap if cap is None else cap
        if prefetch is None or cap is None:
            raise ValueError("RTC preset must define prefetch_steps and rtc_guidance_cap")

    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    resolved = replace(
        execution, control_dt_s=dt, action_steps=info.n_action_steps, prefetch_steps=prefetch, rtc_guidance_cap=cap
    )
    if not same_control_period(dt, info.control_dt_s):
        raise ValueError(f"训练周期 {info.control_dt_s:g}s 与部署周期 {dt:g}s 不一致")
    if prefetch is not None:
        # 预取后至少留出一步动作和一拍交接，超出范围时不替实验者改值。
        if info.future_steps < 3:
            raise ValueError(f"{mode} requires future_steps >= 3 for prediction, execution and handoff")
        maximum = min(info.n_action_steps, info.future_steps - 2)
        if prefetch > maximum:
            raise ValueError(f"{mode} requires execution.prefetch_steps in [1, {maximum}], got {prefetch!r}")
    return resolved


def resolve_deployment_config(policy: PolicyRuntime, runtime: RealConfig) -> RealConfig:
    check_policy_layout(policy)
    info = policy.info
    execution = _resolve_execution(info, runtime.execution)
    if not runtime.hand.enabled:
        raise ValueError("Dexterous policy deployment requires hand.enabled=true")
    fields = policy.observation_shapes
    if unknown := set(fields) - POLICY_OBSERVATIONS:
        raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
    hw = policy.calibrated_rgb_hw
    if hw is not None and hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={hw}, got {runtime.camera.image_shape}")
    if "point_cloud" in fields:
        policy.check_point_count(runtime.pointcloud.num_points)
    runtime.hand.check_rate(execution.control_hz)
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
    table_plane: tuple[float, float, float, float] | None
    hoi: HOITrackingTask | None
    processing: dict


def prepare_vision(inputs: PolicyInputs, task_dir: str | Path | None) -> VisionSetup:
    """只加载模型所需的标定与模板，先核对物体顺序和点数，再检查跟踪后端。"""
    runtime = inputs.runtime
    plane = runtime.load_pointcloud_plane() if inputs.spec.scene else None
    processing = inputs.features.processing_metadata(
        plane, rgb_shape=runtime.camera.image_shape if inputs.spec.rgb else None
    )
    hoi = None
    if inputs.spec.hoi:
        if task_dir is None:
            raise ValueError("HOI policy requires explicit task_dir (--task-dir)")
        hoi = HOITrackingTask(task_dir, runtime.hoi_tracking)
        processing["object_pointcloud"].update(
            **object_layout(hoi.template), **hoi.settings(runtime.execution.hoi_max_age_s)
        )
    training = inputs.info.data_processing
    if training is None:
        raise ValueError("检查点缺少 data_processing 观测定义")
    check_observation_processing(inputs.spec, processing, expected=training)
    if hoi is not None:
        hoi.check_resources()
    return VisionSetup(plane, hoi, processing)
