"""模型加载后解析有效真机配置，在设备连接前校验。"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from dexmani_real.config import positive_seconds
from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.geometry.robot_model import ARM_DOF, HAND_DOF
from dexmani_real.robot.commands import COMMAND_LEASE_NS

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyInfo

    from dexmani_real.config.real import RealConfig


def _resolve_execution(info: PolicyInfo, execution: ExecutionConfig) -> ExecutionConfig:
    if execution.mode not in {"sync", "async", "rtc"}:
        raise ValueError("execution.mode must be sync, async or rtc")
    if execution.mode == "rtc" and not info.supports_rtc:
        raise NotImplementedError("Policy does not support RTC")

    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    if type(dt) not in (int, float) or not 1 <= dt * 1e9 < math.inf:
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
        prefetch_steps = min(action_steps, prediction_steps // 2) if execution.mode == "async" else 1
    if execution.mode != "sync":
        if prediction_steps < 3:
            raise ValueError(f"{execution.mode} requires future_steps >= 3 for prediction, execution and handoff")
        if type(prefetch_steps) is not int or not 1 <= prefetch_steps <= min(action_steps, prediction_steps - 1):
            raise ValueError(
                f"{execution.mode} execution.prefetch_steps={prefetch_steps!r} requires an integer "
                f"in [1, action_steps={action_steps}] and < future_steps={prediction_steps}"
            )
        # 预取后，下一段也要留出一步动作和一槽交接。
        prefetch_steps = min(prefetch_steps, prediction_steps - 2)
    if execution.mode == "rtc":
        cap = execution.rtc_guidance_cap
        if type(cap) not in (int, float) or not math.isfinite(cap) or cap < 0:
            raise ValueError("rtc_guidance_cap requires a finite nonnegative value")
    return replace(execution, control_dt_s=dt, action_steps=action_steps, prefetch_steps=prefetch_steps)


def resolve_deployment_config(info: PolicyInfo, runtime: RealConfig) -> RealConfig:
    control_dim = {"joint": ARM_DOF + HAND_DOF, "eef": EEF_POSE_DIM + HAND_DOF}.get(info.action_mode)
    if control_dim is None:
        raise ValueError(f"Real deployment does not support action_mode={info.action_mode!r}; use joint or eef")
    if info.control_action_dim != control_dim:
        raise ValueError(f"Real {info.action_mode} deployment requires control_action_dim={control_dim}")
    execution = _resolve_execution(info, runtime.execution)
    if not runtime.hand.enabled:
        raise ValueError("Dexterous policy deployment requires hand.enabled=true")
    fields = info.observation_fields
    if "object_pointcloud" in fields:
        if "point_cloud" in fields:
            raise ValueError("HOI 与 point_cloud 不支持混合输入")
        positive_seconds("hoi_max_age_s", execution.hoi_max_age_s)
    elif "point_cloud" in fields:
        cloud = (info.data_processing or {}).get("point_cloud")
        if not isinstance(cloud, dict) or cloud.get("xyz_unit") != "m" or not isinstance(cloud.get("config"), dict):
            raise ValueError("Real point_cloud requires data_processing.point_cloud.config and xyz_unit='m'")
        runtime.pointcloud.validate()
    runtime.validate_robot(hand_target_hz=1.0 / cast(float, execution.control_dt_s))
    return replace(runtime, execution=execution)


def processing_notes(info: PolicyInfo, actual: dict) -> list[str]:
    """对照 Real 导出和部署共用的点云元数据，保留影响本次观测的差异。"""
    training = info.data_processing or {}
    notes = []
    if "object_pointcloud" in actual:
        notes.append(
            f"object_pointcloud: 训练记录={training.get('object_pointcloud')}，现场为实时跟踪的基座系 "
            f"{actual['object_pointcloud']['num_points']} 点，配当前关节快照"
        )
    if "hand_pointcloud" in actual:
        notes.append(
            f"hand_pointcloud: 训练记录={training.get('hand_pointcloud')}，现场={actual['hand_pointcloud']}，"
            "模板点序和 FK 模型需单独核对"
        )
    if "point_cloud" not in actual:
        return notes

    used, recorded = actual["point_cloud"], training["point_cloud"]
    compare_table = used["config"]["remove_table"] and recorded["config"]["remove_table"]
    for current, expected in ((used["config"], recorded["config"]), (used, recorded)):
        for key, value in current.items():
            if key == "config" or (key in {"table_margin_m", "table_plane_abcd"} and not compare_table):
                continue
            if expected[key] != value:
                impact = "现场标定" if key == "table_plane_abcd" else "观测分布"
                notes.append(f"point_cloud.{key}: 训练={expected[key]}，现场={value}（{impact}）")
    return notes
