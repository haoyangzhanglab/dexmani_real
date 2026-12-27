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
    # 无法辨认的拍间命令可能是一次制动，忽略它会把两段轨迹拼在一起。
    positions = commands["kind"] == b"new"
    holds = commands[~positions]
    require_raw(np.isin(holds["kind"], _HOLD_KINDS).all(), "unknown command kind")
    reject_if((holds["attempt_ns"] <= 0).any(), "invalid hold attempt_ns", RawDataError)
    require_raw(np.isin(commands["source"][positions], _POSITION_SOURCES).all(), "invalid position command source")
    requests = commands["hand_request_id"]
    require_raw((requests >= 0).all() and (np.diff(requests[requests != 0]) > 0).all(), "invalid hand request order")
    ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    reject_if((ids <= 0).any() or (np.diff(ids) <= 0).any(), "invalid command identity", RawDataError)
    idx = commands["tick"][positions]
    require_raw(not len(idx) or (0 <= idx[0] and idx[-1] < len(ticks) and (np.diff(idx) > 0).all()), "invalid command tick")
    rows = np.zeros(len(ticks), schema.COMMAND_DTYPE)
    rows[idx] = commands[positions]
    holds.sort(order="attempt_ns")
    counts = holds["attempt_ns"].searchsorted(np.maximum(ticks["control_ns"], rows["attempt_ns"]), "right")
    owner = rows["source"]
    breaks = (np.diff(ticks["generation"]) != 0) | (owner[:-1] != owner[1:])
    gaps = tick_gap(np.diff(ticks["planned_ns"]), np.diff(ticks["control_ns"]), period_ns)
    gaps |= np.diff(ticks["slot"]) != 1
    breaks |= gaps | (np.diff(counts) != 0)
    return rows, CommandBoundaries(holds, counts, gaps, breaks)

def rejection_reasons(ticks, commands, actions, *, hand_enabled, period_ns):
    """同拍动作和跳拍互斥。缺拍、部分提交和回执失败优先保留原始原因。"""
    skipped = ticks["skip_reason"] != b""
    reasons = np.where(skipped, b"conflicting_action_and_skip", b"")
    if hand_enabled:
        reasons[~hand_confirmed(actions)] = b"hand_unconfirmed"
        positions = np.flatnonzero(actions["attempt_ns"] > 0)
        prev, curr = positions[:-1], positions[1:]
        overlap = actions["hand_confirmed_ns"][prev] > actions["attempt_ns"][curr]
        reasons[prev[overlap]] = reasons[curr[overlap]] = b"hand_receipt_order"
    published, taken = actions["arm_published_ns"], actions["arm_taken_ns"]
    start, end = actions["servo_started_ns"], actions["arm_expires_ns"]
    valid = (ticks["cutoff_ns"] <= actions["attempt_ns"]) & (actions["attempt_ns"] <= published)
    valid &= (published < actions["submit_by_ns"]) & (actions["submit_by_ns"] <= end) & (published <= taken)
    valid &= (taken <= start) & (start < end) & (start <= actions["servo_returned_ns"]) & actions["servo_ok"]
    reasons[_arm_out_of_order(commands, actions)] = b"arm_receipt_order"
    reasons[~valid] = b"arm_unconfirmed"
    # 联合提交须在本拍内完成，异步首次伺服另受目标租期约束。
    outside = (ticks["control_ns"] < ticks["planned_ns"]) | (actions["submit_by_ns"] > ticks["planned_ns"] + period_ns)
    reasons[outside] = b"control_window"
    skip = np.where(skipped, ticks["skip_reason"], b"no_action")
    stage = np.where(actions["stage"] == b"", b"incomplete", actions["stage"])
    reasons = np.select([actions["kind"] == b"", stage != b"complete"], [skip, stage], default=reasons)
    with schema.raw_input():
        return reasons.astype(str)

def hand_confirmed(actions):
    start, reply = actions["sdk_started_ns"], actions["sdk_reply_ns"]
    confirmed = actions["hand_confirmed_ns"]
    valid = (actions["hand_request_id"] > 0) & np.isin(actions["sdk_code"], (0, feedback.OVERCURRENT_WARNING_CODE))
    valid &= (np.maximum(actions["attempt_ns"], actions["arm_published_ns"]) <= start) & (start <= reply) & (reply <= confirmed)
    return valid & (confirmed < actions["submit_by_ns"])

def _arm_out_of_order(commands, actions):  # 臂制动可覆盖旧邮箱，只有后继为位置目标时才要求前驱成功返回。
    published = np.flatnonzero((commands["arm_published_ns"] > 0) & (commands["kind"] != b"hand_hold"))
    prev, curr = published[:-1], published[1:]
    returned = commands["servo_returned_ns"][prev]
    confirmed = commands["servo_ok"][prev] & (returned > 0) & (returned <= commands["arm_published_ns"][curr])
    bad = (commands["kind"][curr] != b"arm_hold") & ~confirmed
    return np.isin(actions["command_id"], commands["command_id"][np.r_[prev[bad], curr[bad]]])

def overcurrent_mask(ticks, actions, hand, events, boundaries):
    """检查动作及其引用的反馈。另录的告警按请求号或提交时间窗匹配，未覆盖整个目标保持期。"""
    warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
    affected = actions["overcurrent"] | (actions["sdk_code"] == feedback.OVERCURRENT_WARNING_CODE)
    for field in ("hand_sequence", "control_hand_sequence"):
        seq = ticks[field]
        used = seq > 0
        affected[used] |= warning[seq[used] - hand["sequence"][0]]
    ids = events["request_id"]
    affected |= np.isin(actions["hand_request_id"], ids[ids > 0])
    stamps = events["timestamp_ns"][ids == 0]
    if not len(stamps):
        return affected

    # 连续动作的归属窗口前开后闭，禁止跨过保持或断段。
    holds, next_hold = boundaries.holds, boundaries.next_hold
    control = ticks["control_ns"]
    valid = (actions["hand_confirmed_ns"] > 0) & (actions["servo_returned_ns"] > 0)
    end = np.maximum.reduce([ticks["cutoff_ns"], actions["hand_confirmed_ns"], actions["servo_returned_ns"]])
    start, adjacent = control - 1, valid[1:] & valid[:-1] & ~boundaries.breaks
    np.minimum(start[1:], end[:-1], out=start[1:], where=adjacent)
    if len(holds):
        last = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
        start = np.maximum(start, np.r_[0, np.maximum.accumulate(last)][next_hold])
        end = np.minimum(end, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)
    lo, hi = stamps.searchsorted((start, end), "right")
    return affected | (valid & (hi > lo))
