from typing import NamedTuple, get_args
import numpy as np
from dexmani_real.actions import ActionSource
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.schema import require_raw
from dexmani_real.kinematics import robot_model
from dexmani_real.robots.commands import CommandSubmission, HandHold
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils import CONTINUITY_FACTOR, positive_number, sample_is_fresh

_POSITION_SOURCES = tuple(source.encode() for source in get_args(ActionSource))
_HOLD_KINDS = (b"arm_hold", b"hand_hold")

def command_rows(commands, receipts):
    # 未完成的提交也要写入，缺失目标不能与零关节角混淆。
    rows = np.zeros(len(commands), schema.COMMAND_DTYPE)
    for key in ("arm_target", "hand_target", "request"):
        rows[key].fill(np.nan)
    rows["sdk_code"] = rows["request_slot"] = rows["action_index"] = -1

    for row, (tick, attempt, request) in zip(rows, commands):
        row["tick"] = tick
        if request:
            row["source"], row["kind"], row["hand_mapping"] = request.source, "new", request.mapping or ""
            size = len(request.values)
            row["request_size"] = size
            row["request"][:size] = request.values
            row["request_slot"], row["action_index"] = request.request_slot, request.action_index
        else:
            row["source"] = "hold"
            row["kind"] = "hand_hold" if isinstance(attempt, HandHold) else "arm_hold"

        row["stage"], row["hand_request_id"] = attempt.stage, attempt.hand_request_id
        row["attempt_ns"], row["submit_by_ns"] = attempt.attempt_ns, attempt.submit_by_ns
        row["hand_confirmed_ns"] = attempt.hand_confirmed_ns or 0
        row["hand_feedback_ns"] = attempt.hand_feedback_ns or 0
        if isinstance(attempt, CommandSubmission):
            row["command_id"] = attempt.command_id
            row["overcurrent"] = attempt.overcurrent
            row["arm_expires_ns"] = attempt.arm_expires_ns
            row["arm_published_ns"] = attempt.arm_published_ns or 0
            for key, value in receipts[attempt.command_id].items():
                row[key] = value
            arm = attempt.command.arm_qpos
            if arm is not None and arm.shape == row["arm_target"].shape:
                row["arm_target"] = arm
                if attempt.arm_feedback is not None:
                    row["arm_feedback_ns"], row["arm_feedback_sequence"] = attempt.arm_feedback

        if (hand := attempt.hand_target) is not None and hand.shape == row["hand_target"].shape:
            row["hand_target"] = hand
        if write := attempt.hand_write:
            row["sdk_started_ns"], row["sdk_reply_ns"] = write.started_ns, write.reply_ns or 0
            if write.return_code is not None:
                row["sdk_code"] = write.return_code
    return rows

class CommandBoundaries(NamedTuple):
    holds: np.ndarray
    gaps: np.ndarray
    breaks: np.ndarray

    def row_ranges(self, mask: np.ndarray) -> list[list[int]]:
        """保留满足条件的连续 Raw 行，不能跨过控制断点。"""
        joined = mask[:-1] & mask[1:] & ~self.breaks
        starts = np.flatnonzero(mask & ~np.r_[False, joined])
        stops = np.flatnonzero(mask & ~np.r_[joined, False]) + 1
        return np.column_stack((starts, stops)).tolist()

def index_commands(ticks, commands, period_ns) -> tuple[np.ndarray, CommandBoundaries]:
    """每拍至多一个新目标，拍间保持会断开连续轨迹。"""
    # 未知命令可能是制动，忽略它会把两段轨迹拼在一起。
    is_new = commands["kind"] == b"new"
    holds = commands[~is_new]
    require_raw(np.isin(holds["kind"], _HOLD_KINDS).all(), "unknown command kind")
    require_raw((holds["attempt_ns"] > 0).all(), "invalid hold attempt_ns")

    new_commands = commands[is_new] if len(holds) else commands
    require_raw(np.isin(new_commands["source"], _POSITION_SOURCES).all(), "invalid position command source")

    # 仅比较实际发出的请求。未请求手部时编号为 0，独立手部保持没有臂指令。
    hand_ids = commands["hand_request_id"]
    require_raw(schema.positive_increasing(hand_ids[hand_ids != 0]), "invalid hand request order")
    arm_ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    require_raw(schema.positive_increasing(arm_ids), "invalid command identity")

    tick_ids = new_commands["tick"]
    if tick_ids.size:
        require_raw(
            0 <= tick_ids[0] and tick_ids[-1] < len(ticks) and (tick_ids[1:] > tick_ids[:-1]).all(),
            "invalid command tick",
        )
    actions = new_commands
    if len(new_commands) < len(ticks):
        actions = np.zeros(len(ticks), schema.COMMAND_DTYPE)
        actions[tick_ids] = new_commands

    holds.sort(order="attempt_ns")
    next_hold = holds["attempt_ns"].searchsorted(
        np.maximum(ticks["control_ns"], actions["attempt_ns"]), "right",
    )

    # 时钟断点会使整轮训练数据失效，正常接管只改变控制段。
    gaps = np.diff(ticks["slot"]) != 1
    gaps |= np.diff(ticks["planned_ns"]) != period_ns
    gaps |= np.diff(ticks["control_ns"]) > CONTINUITY_FACTOR * period_ns
    breaks = gaps.copy()
    for values in (ticks["generation"], actions["source"], next_hold):
        breaks |= values[:-1] != values[1:]
    return actions, CommandBoundaries(holds, gaps, breaks)

def rejection_reasons(ticks, commands, actions, *, period_ns):
    """同一拍可能有多处异常，后写入的拒绝原因优先。"""
    stage = actions["stage"]
    reasons = np.zeros(len(actions), dtype=stage.dtype)
    reasons[ticks["skip_reason"] != b""] = b"conflicting_action_and_skip"

    reasons[~hand_confirmed(actions)] = b"hand_unconfirmed"

    # 上一条手部回执晚于下一次提交时，两拍都不能作为监督。
    attempted = np.flatnonzero(actions["attempt_ns"] > 0)
    prev_idx, curr_idx = attempted[:-1], attempted[1:]
    overlap = actions["hand_confirmed_ns"][prev_idx] > actions["attempt_ns"][curr_idx]
    reasons[prev_idx[overlap]] = reasons[curr_idx[overlap]] = b"hand_receipt_order"

    published_ns = actions["arm_published_ns"]
    taken_ns = actions["arm_taken_ns"]
    servo_start_ns = actions["servo_started_ns"]
    expires_ns = actions["arm_expires_ns"]

    arm_ok = (ticks["cutoff_ns"] <= actions["attempt_ns"]) & arm_published(actions)
    arm_ok &= (
        (published_ns <= taken_ns)
        & (taken_ns <= servo_start_ns)
        & (servo_start_ns < expires_ns)
        & (servo_start_ns <= actions["servo_returned_ns"])
        & actions["servo_ok"]
    )
    reasons[_arm_out_of_order(commands, actions)] = b"arm_receipt_order"
    reasons[~arm_ok] = b"arm_unconfirmed"

    # 联合提交须在本拍内完成，异步首次伺服另受目标租期约束。
    outside_window = (
        (ticks["control_ns"] < ticks["planned_ns"])
        | (actions["submit_by_ns"] > ticks["planned_ns"] + period_ns)
    )
    reasons[outside_window] = b"control_window"

    incomplete = stage != b"complete"
    reasons[incomplete] = stage[incomplete]
    reasons[stage == b""] = b"incomplete"
    reasons[actions["kind"] == b""] = b"no_action"
    return reasons

def reject_feedback(reasons, ticks, actions, name, stream, max_age_s):
    """仅检查回执合格的位置目标，等待和制动拍可以没有控制反馈。"""
    max_age_s = positive_number(f"{name}.feedback_max_age_s", max_age_s)
    used_ns = actions["arm_published_ns" if name == "arm" else "hand_confirmed_ns"]
    control_seq = ticks[f"control_{name}_sequence"]
    recorded_ns = actions[f"{name}_feedback_ns"]

    def check(sequence, earliest, visible_by, stamp=None):
        rows = np.flatnonzero(reasons == b"")
        valid = (sequence[rows] >= earliest[rows]) & (sequence[rows] <= stream["sequence"][-1])
        reasons[rows[~valid]] = f"{name}_feedback_sequence"
        rows = rows[valid]

        samples = schema.joint_samples(stream, sequence[rows], "available_ns")
        # 统一为 int64，避免有符号与无符号纳秒混算时丢失精度。
        feedback_ns = samples["timestamp_ns"].view(np.int64)
        positions_ok = robot_model.valid_feedback_positions(name, samples["qpos"]).all(axis=1)
        reasons[rows[~positions_ok]] = f"{name}_feedback_position"
        reasons[rows[~sample_is_fresh(feedback_ns, max_age_s, used_ns[rows])]] = f"{name}_feedback_stale"
        reasons[rows[samples["available_ns"] > visible_by[rows]]] = f"{name}_feedback_unavailable"
        if stamp is not None:
            reasons[rows[feedback_ns != stamp[rows]]] = f"{name}_feedback_timestamp"

    # 手部沿用首次反馈。臂求解与复核可能跨帧，发布时两帧都须有效。
    check(
        control_seq, ticks[f"{name}_sequence"], actions["attempt_ns"],
        recorded_ns if name == "hand" else None,
    )
    if name == "arm":
        check(actions["arm_feedback_sequence"], control_seq, used_ns, recorded_ns)

def arm_published(commands):
    """位置目标和制动共用发布时间窗。是否完成首次伺服另看回执。"""
    published_ns = commands["arm_published_ns"]
    deadline_ns = commands["submit_by_ns"]
    return (
        (commands["attempt_ns"] <= published_ns)
        & (published_ns < deadline_ns)
        & (deadline_ns <= commands["arm_expires_ns"])
    )

def hand_confirmed(actions):
    start_ns, reply_ns = actions["sdk_started_ns"], actions["sdk_reply_ns"]
    confirmed_ns = actions["hand_confirmed_ns"]

    valid = (actions["hand_request_id"] > 0) & np.isin(
        actions["sdk_code"], (0, feedback.OVERCURRENT_WARNING_CODE),
    )
    valid &= (
        (np.maximum(actions["attempt_ns"], actions["arm_published_ns"]) <= start_ns)
        & (start_ns <= reply_ns)
        & (reply_ns <= confirmed_ns)
    )
    return valid & (confirmed_ns < actions["submit_by_ns"])

def _arm_out_of_order(commands, actions):
    # 制动可覆盖旧目标，只有后继为位置目标时才要求前驱成功返回。
    arm_rows = np.flatnonzero((commands["arm_published_ns"] > 0) & (commands["kind"] != b"hand_hold"))
    prev, curr = arm_rows[:-1], arm_rows[1:]
    returned_ns = commands["servo_returned_ns"][prev]
    prev_ok = (
        commands["servo_ok"][prev]
        & (returned_ns > 0)
        & (returned_ns <= commands["arm_published_ns"][curr])
    )
    conflict = (commands["kind"][curr] != b"arm_hold") & ~prev_ok
    return np.isin(
        actions["command_id"],
        commands["command_id"][np.r_[prev[conflict], curr[conflict]]],
    )
