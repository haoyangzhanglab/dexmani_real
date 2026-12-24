from typing import get_args

import numpy as np

from dexmani_real.actions import ActionSource
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils import reject_if, tick_gap

_POSITION_SOURCES = tuple(source.encode() for source in get_args(ActionSource))
_HOLD_KINDS = (b"arm_hold", b"hand_hold")


def actions_by_tick(commands: np.ndarray, num_ticks: int) -> np.ndarray:
    """每拍至多一条位置请求。保持可以在拍间独立下发。"""
    # 无法辨认的拍间命令可能是一次制动，忽略它会把两段轨迹拼在一起。
    positions, holds = np.isin(commands["kind"], (b"new", b"resend")), np.isin(commands["kind"], _HOLD_KINDS)
    require_raw((positions | holds).all(), "unknown command kind")
    reject_if((commands["attempt_ns"][holds] <= 0).any(), "invalid hold attempt_ns", RawDataError)
    require_raw(np.isin(commands["source"][positions], _POSITION_SOURCES).all(), "invalid position command source")
    requests = commands["hand_request_id"]
    if (requests < 0).any() or (np.diff(requests[requests != 0]) <= 0).any():
        raise RawDataError("invalid hand request order")
    ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    reject_if((ids <= 0).any() or (np.diff(ids) <= 0).any(), "invalid command identity", RawDataError)
    idx = commands["tick"][positions]
    if len(idx) and (idx[0] < 0 or idx[-1] >= num_ticks or (np.diff(idx) <= 0).any()):
        raise RawDataError("invalid position command tick")
    rows = np.zeros(num_ticks, schema.COMMAND_DTYPE)
    rows[idx] = commands[positions]
    return rows


def hold_boundaries(ticks: np.ndarray, commands: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    holds = commands[np.isin(commands["kind"], _HOLD_KINDS)]
    holds.sort(order="attempt_ns")
    times = np.maximum(ticks["control_ns"], actions["attempt_ns"])
    return holds, holds["attempt_ns"].searchsorted(times, "right")


def rejection_reasons(ticks, commands, actions, *, overcurrent):
    """按优先级从低到高覆盖。缺拍和部分提交先报告原始原因。"""
    a = actions
    if overcurrent is None:
        reasons = np.full(len(a), "hand_disabled", dtype="U32")
    else:
        reasons = np.where(_hand_confirmed(a), "", "hand_unconfirmed").astype("U32")
        reasons[_hand_out_of_order(a)] = "hand_receipt_order"
        reasons[overcurrent] = "overcurrent"
    published, taken = a["arm_published_ns"], a["arm_taken_ns"]
    start, end = a["servo_started_ns"], a["arm_expires_ns"]
    valid = (ticks["cutoff_ns"] <= a["attempt_ns"]) & (a["attempt_ns"] <= published)
    valid &= (published < a["submit_by_ns"]) & (a["submit_by_ns"] <= end) & (published <= taken)
    valid &= (taken <= start) & (start < end) & (start <= a["servo_returned_ns"]) & a["servo_ok"]
    reasons[_arm_out_of_order(commands, a)] = "arm_receipt_order"
    reasons[~valid] = "arm_unconfirmed"
    stage, skip = a["stage"], ticks["skip_reason"]
    incomplete = np.where(stage == b"", b"incomplete", stage)
    reasons = np.where(stage == b"complete", reasons, incomplete)
    return np.where(a["kind"] == b"", np.where(skip == b"", b"no_action", skip), reasons)


def _hand_confirmed(actions):
    start, retry = actions["sdk_started_ns"].T
    reply, second = actions["sdk_reply_ns"].T
    code, retry_code = actions["sdk_codes"].T
    confirmed = actions["hand_confirmed_ns"]
    first = (actions["hand_request_id"] > 0) & (start > 0) & (actions["arm_published_ns"] <= start) & (start <= reply)
    once = (code == 0) & (reply <= confirmed) & (retry == 0) & (second == 0) & (retry_code == -1)
    retried = (code == feedback.COMMUNICATION_CRC_ERROR_CODE) & (retry_code == 0)
    retried &= (reply <= retry) & (retry <= second) & (second <= confirmed)
    return first & (once | retried) & (confirmed < actions["submit_by_ns"])


def _arm_out_of_order(commands, actions):
    """臂制动可覆盖旧邮箱，只有后继为位置目标时才要求前驱成功返回。"""
    published = np.flatnonzero((commands["arm_published_ns"] > 0) & (commands["kind"] != b"hand_hold"))
    prev, curr = published[:-1], published[1:]
    returned = commands["servo_returned_ns"][prev]
    bad = (commands["kind"][curr] != b"arm_hold") & (
        ~commands["servo_ok"][prev] | (returned <= 0) | (returned > commands["arm_published_ns"][curr])
    )
    ids = commands["command_id"][np.r_[prev[bad], curr[bad]]]
    return np.isin(actions["command_id"], ids)


def _hand_out_of_order(actions):
    positions = np.flatnonzero(actions["attempt_ns"] > 0)
    prev, curr = positions[:-1], positions[1:]
    overlap = actions["hand_confirmed_ns"][prev] > actions["attempt_ns"][curr]
    rejected = np.zeros(len(actions), dtype=bool)
    rejected[prev[overlap]] = rejected[curr[overlap]] = True
    return rejected


def overcurrent_mask(ticks, actions, hand, events, segment_breaks, hold_boundaries):
    """命令告警直接按请求号归属，独立采样告警排除所有与之重叠的动作。"""
    warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
    affected = actions["overcurrent"] | (actions["sdk_codes"] == feedback.OVERCURRENT_WARNING_CODE).any(axis=1)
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
    control = ticks["control_ns"]
    valid = (actions["hand_confirmed_ns"] > 0) & (actions["servo_returned_ns"] > 0)
    end = np.maximum.reduce([ticks["cutoff_ns"], actions["hand_confirmed_ns"], actions["servo_returned_ns"]])
    start, adjacent = control - 1, valid[1:] & valid[:-1] & ~segment_breaks
    start[1:] = np.where(adjacent, np.minimum(start[1:], end[:-1]), start[1:])
    holds, next_hold = hold_boundaries
    if len(holds):
        last = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
        start = np.maximum(start, np.r_[0, np.maximum.accumulate(last)][next_hold])
        end = np.minimum(end, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)
    lo, hi = stamps.searchsorted((start, end), "right")
    return affected | (valid & (hi > lo))


def segment_breaks(ticks: np.ndarray, actions: np.ndarray, hold_count: np.ndarray, period_ns: int) -> np.ndarray:
    """控制权、保持次数、时钟或设备代次有变化时，不允许插值或跨段取监督窗口。"""
    owner, generation = actions["source"], ticks["generation"]
    breaks = (generation[:-1] != generation[1:]) | (owner[:-1] != owner[1:])
    breaks |= np.diff(hold_count) != 0
    breaks |= np.diff(ticks["slot"]) != 1
    breaks |= tick_gap(np.diff(ticks["planned_ns"]), np.diff(ticks["control_ns"]), period_ns)
    return breaks


def row_ranges(mask: np.ndarray, start: int = 0, *, breaks: np.ndarray | None = None) -> list[list[int]]:
    """还原 Raw 左闭右开区间。breaks[i] 表示第 i 行与下一行必须断开。"""
    joined = mask[:-1] & mask[1:]
    if breaks is not None:
        joined &= ~breaks
    # 段首没有前驱，段尾没有后继。
    starts = np.flatnonzero(mask & ~np.r_[False, joined])
    stops = np.flatnonzero(mask & ~np.r_[joined, False]) + 1
    return (np.column_stack((starts, stops)) + start).tolist()
