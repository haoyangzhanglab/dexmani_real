"""模型加载后解析有效真机配置，在设备连接前校验。"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.perception import HOI_NUM_POINTS
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.robot.commands import COMMAND_LEASE_NS
from dexmani_real.robot.model import ARM_DOF, HAND_DOF
from dexmani_real.robot.system import (
    validate_robot_config,
    validate_xhand_target_rate,
)

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo

    from dexmani_real.config.real import RealConfig


def _resolve_execution(info, execution: ExecutionConfig) -> ExecutionConfig:
    if execution.mode not in {"sync", "async", "rtc"}:
        raise ValueError("execution.mode must be sync, async or rtc")
    if execution.mode == "rtc" and not info.supports_rtc:
        raise NotImplementedError("Policy does not support RTC")

    if "object_pointcloud" in info.observation_fields:
        age = execution.hoi_max_age_s
        if type(age) not in (int, float) or not math.isfinite(age) or age <= 0:
            raise ValueError("hoi_max_age_s requires a finite positive value")

    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    if (
        (type(dt) is not int and type(dt) is not float)
        or not 1 <= dt * 1e9 < math.inf
    ):
        raise ValueError(f"execution.control_dt_s must be finite, positive and at least 1 ns; got {dt!r}")
    period_ns = round(dt * 1e9)
    if period_ns >= COMMAND_LEASE_NS:
        raise ValueError(
            f"execution.control_dt_s gives a {period_ns} ns period, which must be "
            f"shorter than the policy command lease ({COMMAND_LEASE_NS} ns)"
        )
    prediction_steps = info.future_steps
    action_steps = info.n_action_steps if execution.action_steps is None else execution.action_steps
    if type(action_steps) is not int or not 1 <= action_steps <= prediction_steps:
        raise ValueError(
            f"execution.action_steps={action_steps!r} requires an integer in "
            f"[1, Checkpoint future_steps={prediction_steps}]"
        )
    prefetch_steps = execution.prefetch_steps
    if prefetch_steps is None:
        prefetch_steps = min(action_steps, prediction_steps - 1) if execution.mode == "async" else 1
    if execution.mode != "sync":
        if (
            type(prefetch_steps) is not int
            or not 1 <= prefetch_steps <= action_steps
        ):
            raise ValueError(
                "async/rtc require integer 1 <= d <= A_exec; "
                f"A_exec={action_steps}, P={prediction_steps}, d={prefetch_steps}"
            )
        if prefetch_steps >= prediction_steps:
            raise ValueError("async/rtc require d < P so a prediction tail remains at handoff")
    if execution.mode == "rtc":
        cap = execution.rtc_guidance_cap
        if (
            (type(cap) is not int and type(cap) is not float)
            or not math.isfinite(cap) or cap < 0
        ):
            raise ValueError("rtc_guidance_cap requires a finite nonnegative value")
    return replace(execution, control_dt_s=dt, action_steps=action_steps, prefetch_steps=prefetch_steps)


def resolve_deployment_config(info, runtime: RealConfig) -> RealConfig:
    control_dim = {"joint": ARM_DOF + HAND_DOF, "eef": EEF_POSE_DIM + HAND_DOF}.get(info.action_mode)
    if control_dim is None:
        raise ValueError(f"Real deployment does not support action_mode={info.action_mode!r}; use joint or eef")
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} deployment requires control_action_dim={control_dim}")
    execution = _resolve_execution(info, runtime.execution)
    if not runtime.hand.enabled:
        raise ValueError("Dexterous policy deployment requires hand.enabled=true")
    if "point_cloud" in info.observation_fields:
        if "object_pointcloud" in info.observation_fields:
            raise ValueError("HOI 与 point_cloud 不支持混合输入")
        runtime.pointcloud.validate()
    runtime = replace(runtime, execution=execution)
    validate_robot_config(runtime)
    validate_xhand_target_rate(1.0 / cast(float, execution.control_dt_s))
    return runtime


def processing_notes(info: PolicyInfo, actual: dict) -> list[str]:
    """按已选择的观测比较可识别的训练元数据，返回终端与 YAML 共用的说明。"""
    training = info.data_processing or {}
    notes = []
    for field, used in actual.items():
        recorded = training.get(field)
        if not isinstance(recorded, dict):
            notes.append(f"{field}: 无法确认，checkpoint 缺少可比较的处理参数")
            continue
        expected = dict(recorded)
        current = dict(used)
        if field == "point_cloud":
            unit = expected.pop("xyz_unit", None)
            if unit not in (None, "m"):
                notes.append(f"point_cloud.xyz_unit: 训练={unit}，现场=m，无法确认兼容性")

            # Real 的用户参数在 config 内；模拟数据可直接声明采样点数。
            config = current.pop("config")
            current.update(config)
            trained_config = expected.pop("config", {})
            if isinstance(trained_config, dict):
                for key, value in trained_config.items():
                    expected[key if key in config else f"config.{key}"] = value
            if not config["remove_table"] or expected.get("remove_table") is False:
                for key in ("table_margin_m", "table_plane_abcd"):
                    current.pop(key, None)
                    expected.pop(key, None)
        missing = current.keys() - expected.keys()
        if missing:
            notes.append(f"{field}: 无法确认训练值 {', '.join(sorted(missing))}")
        for key, value in current.items():
            if key in expected and expected[key] != value:
                impact = "现场标定" if key == "table_plane_abcd" else "观测分布"
                notes.append(f"{field}.{key}: 训练={expected[key]}，现场={value}（{impact}）")
        for key in sorted(expected.keys() - current.keys()):
            notes.append(f"{field}.{key}: 训练={expected[key]}，缺少可直接比较的现场元数据")
        if field == "hand_pointcloud":
            notes.append("hand_pointcloud: 点数以外的模板点序和 FK 模型身份无法由现有元数据确认")
    if "object_pointcloud" in info.observation_fields:
        recorded = training.get("object_pointcloud")
        source = recorded if isinstance(recorded, dict) else {}
        notes.append(f"object_pointcloud: 训练关节来源={source.get('joint_state_source', '无法确认')}，"
                     f"训练点数={source.get('num_points', '无法确认')}，"
                     f"现场为实时跟踪的基座系 {HOI_NUM_POINTS} 点，配当前关节快照")
    return notes
