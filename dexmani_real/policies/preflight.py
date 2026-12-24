from dataclasses import dataclass, replace
from pathlib import Path

from dexmani_real.actions import ACTION_BY_MODE, ACTION_DIMS, action_metadata
from dexmani_real.configs.real import XYZRGB_DIM, ExecutionConfig
from dexmani_real.object_tracking.task import HOITrackingTask
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, POLICY_OBSERVATIONS, object_layout
from dexmani_real.robots.commands import COMMAND_LEASE_NS
from dexmani_real.utils import logger, reject_if, require, same_control_period, sampling_period_ns


def check_policy_layout(policy, runtime) -> None:
    info = policy.info
    key = ACTION_BY_MODE.get(info.action_mode)
    if key is None or policy.action_key != key:
        raise ValueError(f"unknown action mode {info.action_mode}")
    require(info.control_action_dim == ACTION_DIMS[key], f"{key}: invalid action dimension")
    training = info.data_processing
    require(isinstance(training, dict) and training.get(key) == action_metadata(key), f"{key} 动作定义或提交条件不符")
    fields = policy.observation_shapes
    if unknown := set(fields) - POLICY_OBSERVATIONS:
        raise ValueError(f"Real has no live producer for requested modalities: {sorted(unknown)}")
    fixed = FIXED_OBSERVATION_SHAPES | {"hand_pointcloud": (runtime.hand_num_points, 3)}
    for name in fixed.keys() & fields.keys():
        require(fields[name] == fixed[name], f"{name}: checkpoint {fields[name]}, Real {fixed[name]}")
    if "point_cloud" in fields:
        shape = fields["point_cloud"]
        reject_if(len(shape) != 2 or shape[-1] not in (3, XYZRGB_DIM), "expected point cloud [N,3] or [N,6]")
        policy.check_point_count(runtime.pointcloud.num_points)
    hw = policy.calibrated_rgb_hw
    if hw is not None and hw != runtime.camera.image_shape:
        raise ValueError(f"Calibrated RGB requires camera (height, width)={hw}, got {runtime.camera.image_shape}")


def _resolve_execution(info, execution: ExecutionConfig) -> ExecutionConfig:
    mode, prefetch = execution.mode, execution.prefetch_steps
    if mode == "rtc":
        require(info.supports_rtc, "Policy does not support RTC", NotImplementedError)
        reject_if(prefetch is None or execution.rtc_guidance_cap is None, "missing RTC parameters")
    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    require(same_control_period(dt, info.control_dt_s), f"训练周期 {info.control_dt_s:g}s 与部署周期 {dt:g}s 不一致")
    if prefetch is not None:
        # 预取后至少留出一步动作和一拍交接，超出范围时不替实验者改值。
        reject_if(info.future_steps < 3, f"{mode} requires future_steps >= 3 for prediction, execution and handoff")
        maximum = min(info.n_action_steps, info.future_steps - 2)
        reject_if(prefetch > maximum, f"{mode} requires execution.prefetch_steps in [1, {maximum}], got {prefetch!r}")
    return replace(execution, control_dt_s=dt, action_steps=info.n_action_steps)


def resolve_deployment_config(policy, runtime):
    require(runtime.hand.enabled, "Dexterous policy deployment requires hand.enabled=true")
    check_policy_layout(policy, runtime)
    execution = _resolve_execution(policy.info, runtime.execution)
    budget_ns = runtime.hand.submission_budget_ns
    period_ns = runtime.control_period_ns(execution.control_hz)
    max_age_ns = round(execution.max_prediction_age_s * 1e9)
    require(period_ns < COMMAND_LEASE_NS, "control_dt_s must fit the arm command lease")
    require(max_age_ns > budget_ns, "max_prediction_age_s must cover hand submission")
    if execution.prefetch_steps and max_age_ns <= execution.prefetch_steps * period_ns + budget_ns:
        logger.warning("按预取上限等待将耗尽首步提交预算，请核对 prefetch_steps。")
    return replace(runtime, execution=execution)


@dataclass(frozen=True)
class VisionSetup:
    table_plane: tuple[float, float, float, float] | None
    hoi: HOITrackingTask | None
    processing: dict


def prepare_vision(inputs, task_dir: str | Path | None) -> VisionSetup:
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
    for name, actual in processing.items():
        expected = inputs.info.data_processing.get(name)
        require(isinstance(expected, dict), f"{name}: 缺少训练预处理参数")
        expected = expected.copy()
        if name in inputs.spec.tactile_fields:
            # 校准结果属于当次设备会话，启动时单独核对。
            for key in ("calibrated", "bias_applied", "mixed"):
                expected.pop(key, None)
        if name == "point_cloud" and not runtime.pointcloud.remove_table:
            expected["config"] = dict(expected.get("config", {}), table_margin_m=runtime.pointcloud.table_margin_m)
        alignment = expected.get("alignment", {})
        hz = actual["alignment"].get("arm_hz")
        if hz and isinstance(alignment, dict) and "arm_hz" in alignment:
            period = sampling_period_ns(alignment["arm_hz"], name="arm_hz")
            require(period == sampling_period_ns(hz), f"{name}: 训练与实际机械臂采样周期不一致")
            expected["alignment"] = dict(alignment, arm_hz=hz)
        require(actual == expected, f"{name}: 训练与实际预处理不一致")
    if hoi is not None:
        hoi.check_resources()
    return VisionSetup(plane, hoi, processing)
