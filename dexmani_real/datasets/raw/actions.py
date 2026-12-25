from typing import NamedTuple, get_args
import numpy as np
from dexmani_real.actions import ActionSource
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils import reject_if, tick_gap

_POSITION_SOURCES = tuple(source.encode() for source in get_args(ActionSource))
_HOLD_KINDS = (b"arm_hold", b"hand_hold")

class HoldBoundaries(NamedTuple):
    holds: np.ndarray
    next_hold: np.ndarray
    breaks: np.ndarray

def index_commands(ticks, commands, period_ns) -> tuple[np.ndarray, HoldBoundaries]:
    """每拍至多一个新目标。拍间保持同时决定断段和告警归属。"""
    # 无法辨认的拍间命令可能是一次制动，忽略它会把两段轨迹拼在一起。
    kinds = commands["kind"]
    positions = kinds == b"new"
    holds = commands[~positions]
    require_raw(np.isin(holds["kind"], _HOLD_KINDS).all(), "unknown command kind")
    # Raw v2 的第二列是保留位。写入结果不明确时，不能把后续一次写入当作原请求的回执。
    unused = (commands["sdk_codes"][:, 1] == -1) & (commands["sdk_started_ns"][:, 1] == 0) & (commands["sdk_reply_ns"][:, 1] == 0)
    require_raw(unused.all(), "expected a single SDK write per command")
    reject_if((holds["attempt_ns"] <= 0).any(), "invalid hold attempt_ns", RawDataError)
    require_raw(np.isin(commands["source"][positions], _POSITION_SOURCES).all(), "invalid position command source")
    requests = commands["hand_request_id"]
    require_raw((requests >= 0).all() and (np.diff(requests[requests != 0]) > 0).all(), "invalid hand request order")
    ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    reject_if((ids <= 0).any() or (np.diff(ids) <= 0).any(), "invalid command identity", RawDataError)
    idx = commands["tick"][positions]
    if len(idx) and (idx[0] < 0 or idx[-1] >= len(ticks) or (np.diff(idx) <= 0).any()):
        raise RawDataError("invalid position command tick")
    rows = np.zeros(len(ticks), schema.COMMAND_DTYPE)
    rows[idx] = commands[positions]
    holds.sort(order="attempt_ns")
    counts = holds["attempt_ns"].searchsorted(np.maximum(ticks["control_ns"], rows["attempt_ns"]), "right")
    owner = rows["source"]
    breaks = (np.diff(ticks["generation"]) != 0) | (owner[:-1] != owner[1:])
    breaks |= (np.diff(counts) != 0) | (np.diff(ticks["slot"]) != 1)
    breaks |= tick_gap(np.diff(ticks["planned_ns"]), np.diff(ticks["control_ns"]), period_ns)
    return rows, HoldBoundaries(holds, counts, breaks)

def rejection_reasons(ticks, commands, actions, *, overcurrent):  # 缺拍和部分提交优先报告原始原因。
    if overcurrent is None:
        reasons = np.full(len(actions), "hand_disabled", dtype="U32")
    else:
        reasons = np.where(_hand_confirmed(actions), "", "hand_unconfirmed").astype("U32")
        reasons[_hand_out_of_order(actions)] = "hand_receipt_order"
        reasons[overcurrent] = "overcurrent"
    published, taken = actions["arm_published_ns"], actions["arm_taken_ns"]
    start, end = actions["servo_started_ns"], actions["arm_expires_ns"]
    valid = (ticks["cutoff_ns"] <= actions["attempt_ns"]) & (actions["attempt_ns"] <= published)
    valid &= (published < actions["submit_by_ns"]) & (actions["submit_by_ns"] <= end) & (published <= taken)
    valid &= (taken <= start) & (start < end) & (start <= actions["servo_returned_ns"]) & actions["servo_ok"]
    reasons[_arm_out_of_order(commands, actions)] = "arm_receipt_order"
    reasons[~valid] = "arm_unconfirmed"
    stage, skip = actions["stage"], ticks["skip_reason"]
    incomplete = np.where(stage == b"", b"incomplete", stage)
    reasons = np.where(stage == b"complete", reasons, incomplete)
    return np.where(actions["kind"] == b"", np.where(skip == b"", b"no_action", skip), reasons)

def _hand_confirmed(actions):
    start, reply = actions["sdk_started_ns"][:, 0], actions["sdk_reply_ns"][:, 0]
    confirmed = actions["hand_confirmed_ns"]
    valid = (actions["hand_request_id"] > 0) & (actions["sdk_codes"][:, 0] == 0)
    valid &= (actions["arm_published_ns"] <= start) & (start <= reply) & (reply <= confirmed)
    return valid & (confirmed < actions["submit_by_ns"])

def _arm_out_of_order(commands, actions):  # 臂制动可覆盖旧邮箱，只有后继为位置目标时才要求前驱成功返回。
    published = np.flatnonzero((commands["arm_published_ns"] > 0) & (commands["kind"] != b"hand_hold"))
    prev, curr = published[:-1], published[1:]
    returned = commands["servo_returned_ns"][prev]
    bad = (commands["kind"][curr] != b"arm_hold") & (~commands["servo_ok"][prev] | (returned <= 0) |
                                                     (returned > commands["arm_published_ns"][curr]))
    return np.isin(actions["command_id"], commands["command_id"][np.r_[prev[bad], curr[bad]]])

def _hand_out_of_order(actions):
    positions = np.flatnonzero(actions["attempt_ns"] > 0)
    prev, curr = positions[:-1], positions[1:]
    overlap = actions["hand_confirmed_ns"][prev] > actions["attempt_ns"][curr]
    rejected = np.zeros(len(actions), dtype=bool)
    rejected[prev[overlap]] = rejected[curr[overlap]] = True
    return rejected

def overcurrent_mask(ticks, actions, hand, events, boundaries):  # 命令告警直接按请求号归属，独立采样告警排除所有与之重叠的动作。
    warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
    affected = actions["overcurrent"] | (actions["sdk_codes"][:, 0] == feedback.OVERCURRENT_WARNING_CODE)
    for field in ("hand_sequence", "control_hand_sequence"):
        seq = ticks[field]
        used = seq > 0
        affected[used] |= warning[seq[used] - hand["sequence"][0]]
    ids = events["request_id"]
    affected |= np.isin(actions["hand_request_id"], ids[ids > 0])
    stamps = events["timestamp_ns"][ids == 0]
    if not len(stamps):
        return affected

    holds, next_hold, segment_breaks = boundaries  # 连续动作的归属窗口前开后闭，禁止跨过保持或断段。
    control = ticks["control_ns"]
    valid = (actions["hand_confirmed_ns"] > 0) & (actions["servo_returned_ns"] > 0)
    end = np.maximum.reduce([ticks["cutoff_ns"], actions["hand_confirmed_ns"], actions["servo_returned_ns"]])
    start, adjacent = control - 1, valid[1:] & valid[:-1] & ~segment_breaks
    start[1:] = np.where(adjacent, np.minimum(start[1:], end[:-1]), start[1:])
    if len(holds):
        last = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
        start = np.maximum(start, np.r_[0, np.maximum.accumulate(last)][next_hold])
        end = np.minimum(end, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)
    lo, hi = stamps.searchsorted((start, end), "right")
    return affected | (valid & (hi > lo))

def row_ranges(mask: np.ndarray, start: int = 0, *, breaks: np.ndarray | None = None) -> list[list[int]]:
    """还原 Raw 左闭右开区间。breaks[i] 表示第 i 行与下一行必须断开。"""
    joined = mask[:-1] & mask[1:]
    if breaks is not None:
        joined &= ~breaks
    starts = np.flatnonzero(mask & ~np.r_[False, joined])  # 段首没有前驱，段尾没有后继。
    stops = np.flatnonzero(mask & ~np.r_[joined, False]) + 1
    return (np.column_stack((starts, stops)) + start).tolist()
