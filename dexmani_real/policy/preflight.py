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
    mode, horizon = execution.mode, info.future_steps
    if mode not in {"sync", "async", "rtc"}:
        raise ValueError("execution.mode must be sync, async or rtc")
    if mode == "rtc":
        if not info.supports_rtc:
            raise NotImplementedError("Policy does not support RTC")
        cap = execution.rtc_guidance_cap
        if type(cap) not in (int, float) or not 0 <= cap < math.inf:
            raise ValueError("rtc_guidance_cap requires a finite nonnegative value")

    dt = info.control_dt_s if execution.control_dt_s is None else execution.control_dt_s
    if type(dt) not in (int, float) or not 1 <= dt * 1e9 < math.inf:
        raise ValueError(f"execution.control_dt_s must be finite and at least 1 ns, got {dt!r}")
    if round(dt * 1e9) >= COMMAND_LEASE_NS:
        raise ValueError(f"control period must be shorter than the command lease ({COMMAND_LEASE_NS} ns)")
    steps = info.n_action_steps if execution.action_steps is None else execution.action_steps
    if type(steps) is not int or not 1 <= steps <= horizon:
        raise ValueError(f"execution.action_steps must be an integer in [1, {horizon}], got {steps!r}")

    prefetch = execution.prefetch_steps
    if prefetch is None:
        prefetch = min(steps, horizon // 2) if mode == "async" else 1
    if mode != "sync":
        if horizon < 3:
            raise ValueError(f"{mode} requires future_steps >= 3 for prediction, execution and handoff")
        maximum = min(steps, horizon - 1)
        if type(prefetch) is not int or not 1 <= prefetch <= maximum:
            raise ValueError(f"execution.prefetch_steps must be an integer in [1, {maximum}], got {prefetch!r}")
        # 预取后，下一段也要留出一步动作和一槽交接。
        prefetch = min(prefetch, horizon - 2)
    return replace(execution, control_dt_s=dt, action_steps=steps, prefetch_steps=prefetch)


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
    # 旧检查点未必记录每项滤波参数。预检要求的 config 和米制单位仍须存在。
    compare_table = used["config"]["remove_table"] and recorded["config"].get("remove_table")
    for current, expected in ((used["config"], recorded["config"]), (used, recorded)):
        for key, value in current.items():
            if key == "config" or (key in {"table_margin_m", "table_plane_abcd"} and not compare_table):
                continue
            training_value = expected.get(key, "未记录")
            if training_value != value:
                impact = "现场标定" if key == "table_plane_abcd" else "观测分布"
                notes.append(f"point_cloud.{key}: 训练={training_value}，现场={value}（{impact}）")
    return notes
