"""整轮核对控制连续性和提交证据，再按实际控制者选择监督行。"""

import numpy as np
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.command_log import arm_published, hand_confirmed
from dexmani_real.datasets.raw.schema import RawDataError, reject_first, require_raw
from dexmani_real.utils import sample_is_fresh

SUPERVISION_SOURCES = {
    "human": {"teleop", "dagger_intervention"},
    "policy": {"policy_rollout"},
}
HOLD_REASONS = (
    b"arm_hold_pending", b"expert_paused", b"vr_wait", b"return_pending",
    b"prediction_pending", b"discard_pending", b"control_changed", b"hoi_before_segment",
)

def sample_age_limits(runtime) -> dict[str, float]:
    """导出观测和 VR 的时效配置。控制反馈按各轮 Raw 记录的设备参数验收。"""
    return {
        "arm": runtime.arm.feedback_max_age_s,
        "hand": runtime.hand.feedback_max_age_s,
        "camera": runtime.camera.max_frame_age_s,
        "cloud": runtime.execution.hoi_max_age_s,
        "vr": runtime.teleop.vr_stale_threshold_s,
        "tactile": runtime.hand.tactile_max_age_s,
    }

def validate_vr(reader, expert, max_age_s):
    """仅人工动作依赖 VR，臂手反馈已由 Raw 和回放共用的验收检查。"""
    vr = reader.latest("vr", expert)
    wrist_ns = vr["wrist_recv_ts_ns"]
    hand_ns = vr["landmarks_recv_ts_ns"] if reader.hand_enabled else wrist_ns
    reject_first(
        (np.minimum(wrist_ns, hand_ns) != vr["recv_ts_ns"])
        | (np.maximum(wrist_ns, hand_ns) > vr["available_ns"]),
        "invalid_vr_clock", "vr", ticks=expert,
    )
    reject_first(
        ~sample_is_fresh(vr["recv_ts_ns"], max_age_s, reader.ticks["cutoff_ns"][expert]),
        "vr_source_stale", "vr", stamps=vr["recv_ts_ns"], ticks=expert,
    )
    for field in ("wrist_pos", "wrist_quat_wxyz", "landmarks"):
        valid = np.isfinite(vr[field]).reshape(len(vr), -1).all(axis=1)
        reject_first(~valid, "invalid_" + field, "vr", ticks=expert)
    reject_first(~vr["wrist_quat_wxyz"].any(axis=1), "zero_wrist_quaternion", "vr", ticks=expert)

def validate_control(reader, collection) -> np.ndarray:
    """核对整轮控制记录，返回所有实际提交新目标的 Raw 拍号。"""
    ticks, actions = reader.ticks, reader.actions
    boundaries = reader.boundaries

    holds = boundaries.holds
    reject_first(holds["stage"] != b"complete", "incomplete_submission", "control", ticks=holds["tick"])
    arm_hold = holds["kind"] == b"arm_hold"
    reject_first(arm_hold & ~arm_published(holds), "arm_hold_unpublished", "arm", ticks=holds["tick"])
    reject_first(~arm_hold & ~hand_confirmed(holds), "hand_hold_unconfirmed", "hand", ticks=holds["tick"])

    active = actions["kind"] == b"new"
    reasons = reader.rejection
    rejected = active & (reasons != b"")
    if rejected.any():
        tick = int(rejected.argmax())
        reason = reasons[tick].decode(errors="replace")
        device = reason.partition("_")[0]
        raise RawDataError(reason, tick=tick, device=device if device in ("arm", "hand") else "control")

    if collection == "teleop":
        # 两个控制拍之间也可能按下离合，不能只查 HOLD 拍。
        events = reader.events
        reject_first(
            events["name"] == b"clutch", "clutch", "vr",
            ticks=events["tick"], stamps=events["timestamp_ns"],
        )

    phase = ticks["phase"]
    holding = (phase == b"HOLD") & ~active & (collection == "dagger_intervention")
    source_ok = holding.copy()
    for state, owner in schema.CONTROL_SOURCES[collection].items():
        source_ok |= (phase == state) & (~active | (actions["source"] == owner))
    reject_first(~source_ok, "unexpected_control_source", "control")

    # 即使只导出专家动作，也要检查策略执行期间的断点。
    later_ticks = range(1, len(ticks))
    reject_first(boundaries.gaps, "control_gap", "control", ticks=later_ticks)
    changed = phase[1:] != phase[:-1]
    generation = ticks["generation"]
    reject_first(
        changed & (generation[1:] <= generation[:-1]),
        "unmarked_handoff", "control", ticks=later_ticks,
    )
    interrupted = active[1:] & active[:-1] & ~changed & boundaries.breaks
    reject_first(interrupted, "unexpected_hold", "control", ticks=later_ticks)

    # 只允许启动等待、正常交接和停止前尚未提交的末拍。
    skip = ticks["skip_reason"]
    waiting = holding & np.isin(skip, HOLD_REASONS)
    waiting[-1] |= skip[-1] == b"stopped_before_submit"

    rows = np.flatnonzero(active)
    first_action = rows[0] if len(rows) else len(ticks)
    startup = (b"vr_start", b"vr_pending") if collection == "teleop" else (b"prediction_pending",)
    waiting[:first_action] |= np.isin(skip[:first_action], startup)

    missing = ~active & ~waiting
    if missing.any():
        tick = int(missing.argmax())
        reason = skip[tick].decode(errors="replace") or "missing_action"
        raise RawDataError(reason, tick=tick, device="vr" if reason.startswith("vr_") else "control")
    return rows

def training_rows(reader, supervision, *, vr_max_age_s: float) -> np.ndarray | None:
    """每轮只接受一个连续训练段，无专家动作的 DAgger 轮跳过。"""
    source = reader.source_metadata
    if issue := schema.interruption_reason(source):
        raise RawDataError(issue, tick=source["failure_tick"], device="control")

    collection = source["collection_source"]
    require_raw(
        collection in SUPERVISION_SOURCES[supervision],
        f"{collection} outside --supervision {supervision}",
    )

    rows = validate_control(reader, collection)
    if collection == "dagger_intervention":
        rows = rows[reader.ticks["phase"][rows] == b"EXPERT"]
        if not len(rows):
            return None
    else:
        require_raw(len(rows), "no_actions")

    if supervision == "human":
        validate_vr(reader, rows, vr_max_age_s)
    reject_first(np.diff(rows) != 1, "multiple_training_segments", "control", ticks=rows[1:])
    return rows
