from typing import NamedTuple, get_args
import numpy as np
from dexmani_real.actions import ActionSource
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils import reject_if, tick_gap

_POSITION_SOURCES = tuple(source.encode() for source in get_args(ActionSource))
_HOLD_KINDS = (b"arm_hold", b"hand_hold")

class CommandBoundaries(NamedTuple):
    holds: np.ndarray
    next_hold: np.ndarray
    gaps: np.ndarray
    breaks: np.ndarray

    def row_ranges(self, mask: np.ndarray) -> list[list[int]]:
        """保留满足条件的连续 Raw 行，不能跨过控制断点。"""
        joined = mask[:-1] & mask[1:] & ~self.breaks
        starts = np.flatnonzero(mask & ~np.r_[False, joined])
        stops = np.flatnonzero(mask & ~np.r_[joined, False]) + 1
        return np.column_stack((starts, stops)).tolist()

def index_commands(ticks, commands, period_ns) -> tuple[np.ndarray, CommandBoundaries]:
    """每拍至多一个新目标。拍间保持同时决定断段和告警归属。"""
    # 未知命令可能是制动，忽略它会把两段轨迹拼在一起。
    is_new = commands["kind"] == b"new"
    holds = commands[~is_new]
    require_raw(np.isin(holds["kind"], _HOLD_KINDS).all(), "unknown command kind")
    reject_if((holds["attempt_ns"] <= 0).any(), "invalid hold attempt_ns", RawDataError)
    new_commands = commands[is_new]
    require_raw(np.isin(new_commands["source"], _POSITION_SOURCES).all(), "invalid position command source")

    hand_ids = commands["hand_request_id"]
    require_raw((hand_ids >= 0).all() and (np.diff(hand_ids[hand_ids != 0]) > 0).all(), "invalid hand request order")
    arm_ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    reject_if((arm_ids <= 0).any() or (np.diff(arm_ids) <= 0).any(), "invalid command identity", RawDataError)

    tick_ids = new_commands["tick"]
    require_raw(
        not len(tick_ids) or (0 <= tick_ids[0] and tick_ids[-1] < len(ticks) and (np.diff(tick_ids) > 0).all()),
        "invalid command tick",
    )
    actions = np.zeros(len(ticks), schema.COMMAND_DTYPE)
    actions[tick_ids] = new_commands

    holds.sort(order="attempt_ns")
    next_hold = holds["attempt_ns"].searchsorted(np.maximum(ticks["control_ns"], actions["attempt_ns"]), "right")

    owner = actions["source"]
    breaks = (np.diff(ticks["generation"]) != 0) | (owner[:-1] != owner[1:])
    gaps = tick_gap(np.diff(ticks["planned_ns"]), np.diff(ticks["control_ns"]), period_ns)
    gaps |= np.diff(ticks["slot"]) != 1
    breaks |= gaps | (np.diff(next_hold) != 0)
    return actions, CommandBoundaries(holds, next_hold, gaps, breaks)

def rejection_reasons(ticks, commands, actions, *, hand_enabled, period_ns):
    """同拍动作和跳拍互斥。缺拍、部分提交和回执失败优先保留原始原因。"""
    skipped = ticks["skip_reason"] != b""
    reasons = np.where(skipped, b"conflicting_action_and_skip", b"")
    if hand_enabled:
        reasons[~hand_confirmed(actions)] = b"hand_unconfirmed"
        attempted = np.flatnonzero(actions["attempt_ns"] > 0)
        prev, curr = attempted[:-1], attempted[1:]
        overlap = actions["hand_confirmed_ns"][prev] > actions["attempt_ns"][curr]
        reasons[prev[overlap]] = reasons[curr[overlap]] = b"hand_receipt_order"

    published_ns, taken_ns = actions["arm_published_ns"], actions["arm_taken_ns"]
    servo_start_ns, expires_ns = actions["servo_started_ns"], actions["arm_expires_ns"]
    arm_ok = (ticks["cutoff_ns"] <= actions["attempt_ns"]) & (actions["attempt_ns"] <= published_ns)
    arm_ok &= (
        (published_ns < actions["submit_by_ns"]) & (actions["submit_by_ns"] <= expires_ns)
        & (published_ns <= taken_ns)
    )
    arm_ok &= (
        (taken_ns <= servo_start_ns) & (servo_start_ns < expires_ns)
        & (servo_start_ns <= actions["servo_returned_ns"]) & actions["servo_ok"]
    )
    reasons[_arm_out_of_order(commands, actions)] = b"arm_receipt_order"
    reasons[~arm_ok] = b"arm_unconfirmed"

    # 联合提交须在本拍内完成，异步首次伺服另受目标租期约束。
    outside = (ticks["control_ns"] < ticks["planned_ns"]) | (actions["submit_by_ns"] > ticks["planned_ns"] + period_ns)
    reasons[outside] = b"control_window"

    skip = np.where(skipped, ticks["skip_reason"], b"no_action")
    stage = np.where(actions["stage"] == b"", b"incomplete", actions["stage"])
    reasons = np.select([actions["kind"] == b"", stage != b"complete"], [skip, stage], default=reasons)
    with schema.raw_input():
        return reasons.astype(str)

def hand_confirmed(actions):
    start_ns, reply_ns = actions["sdk_started_ns"], actions["sdk_reply_ns"]
    confirmed_ns = actions["hand_confirmed_ns"]
    valid = (actions["hand_request_id"] > 0) & np.isin(actions["sdk_code"], (0, feedback.OVERCURRENT_WARNING_CODE))
    valid &= (
        (np.maximum(actions["attempt_ns"], actions["arm_published_ns"]) <= start_ns)
        & (start_ns <= reply_ns) & (reply_ns <= confirmed_ns)
    )
    return valid & (confirmed_ns < actions["submit_by_ns"])

def _arm_out_of_order(commands, actions):
    # 制动可覆盖旧目标，只有后继为位置目标时才要求前驱成功返回。
    arm_rows = np.flatnonzero((commands["arm_published_ns"] > 0) & (commands["kind"] != b"hand_hold"))
    prev, curr = arm_rows[:-1], arm_rows[1:]
    returned_ns = commands["servo_returned_ns"][prev]
    prev_ok = commands["servo_ok"][prev] & (returned_ns > 0) & (returned_ns <= commands["arm_published_ns"][curr])
    conflict = (commands["kind"][curr] != b"arm_hold") & ~prev_ok
    return np.isin(actions["command_id"], commands["command_id"][np.r_[prev[conflict], curr[conflict]]])

def overcurrent_mask(ticks, actions, hand, events, boundaries):
    """检查动作及其引用的反馈。另录的告警按请求号或提交时间窗匹配，未覆盖整个目标保持期。"""
    warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
    affected = actions["overcurrent"] | (actions["sdk_code"] == feedback.OVERCURRENT_WARNING_CODE)
    for field in ("hand_sequence", "control_hand_sequence"):
        seq = ticks[field]
        used = seq > 0
        affected[used] |= warning[seq[used] - hand["sequence"][0]]

    request_ids = events["request_id"]
    affected |= np.isin(actions["hand_request_id"], request_ids[request_ids > 0])
    warning_ns = events["timestamp_ns"][request_ids == 0]
    if not len(warning_ns):
        return affected

    # 连续动作的归属窗口前开后闭，禁止跨过保持或断段。
    holds, next_hold = boundaries.holds, boundaries.next_hold
    control_ns = ticks["control_ns"]
    has_receipts = (actions["hand_confirmed_ns"] > 0) & (actions["servo_returned_ns"] > 0)
    end_ns = np.maximum.reduce([ticks["cutoff_ns"], actions["hand_confirmed_ns"], actions["servo_returned_ns"]])
    start_ns, adjacent = control_ns - 1, has_receipts[1:] & has_receipts[:-1] & ~boundaries.breaks
    np.minimum(start_ns[1:], end_ns[:-1], out=start_ns[1:], where=adjacent)

    if len(holds):
        hold_end_ns = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
        start_ns = np.maximum(start_ns, np.r_[0, np.maximum.accumulate(hold_end_ns)][next_hold])
        end_ns = np.minimum(end_ns, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)

    lo, hi = warning_ns.searchsorted((start_ns, end_ns), "right")
    return affected | (has_receipts & (hi > lo))
