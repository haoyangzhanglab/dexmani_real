"""将命令与设备回执归到控制拍，找出可回放、可监督的连续片段。"""

from typing import get_args

import numpy as np

from dexmani_real.actions import ActionSource
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.schema import RawDataError
from dexmani_real.robots.xhand import feedback
from dexmani_real.utils.timing import tick_gap

_POSITION_SOURCES = tuple(source.encode() for source in get_args(ActionSource))
_HOLD_KINDS = (b"arm_hold", b"hand_hold")


def actions_by_tick(commands: np.ndarray, num_ticks: int) -> np.ndarray:
    """每拍至多一条位置请求。保持可以在拍间独立下发。"""
    # 无法辨认的拍间命令可能是一次制动，忽略它会把两段轨迹拼在一起。
    positions = np.isin(commands["kind"], (b"new", b"resend"))
    holds = np.isin(commands["kind"], _HOLD_KINDS)
    if not (positions | holds).all():
        raise RawDataError("unknown command kind")
    if (commands["attempt_ns"][holds] <= 0).any():
        raise RawDataError("invalid hold attempt_ns")
    if not np.isin(commands["source"][positions], _POSITION_SOURCES).all():
        raise RawDataError("invalid position command source")
    requests = commands["hand_request_id"]
    if (requests < 0).any() or (np.diff(requests[requests != 0]) <= 0).any():
        raise RawDataError("invalid hand request order")
    ids = commands["command_id"][commands["kind"] != b"hand_hold"]
    if (ids <= 0).any() or (np.diff(ids) <= 0).any():
        raise RawDataError("invalid command identity")
    idx = commands["tick"][positions]
    if len(idx) and (idx[0] < 0 or idx[-1] >= num_ticks or (np.diff(idx) <= 0).any()):
        raise RawDataError("invalid position command tick")
    rows = np.zeros(num_ticks, schema.COMMAND_DTYPE)
    rows[idx] = commands[positions]
    return rows


def hold_boundaries(ticks: np.ndarray, commands: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按实际提交时刻分段。同一控制拍内也可能先保持再发送位置。"""
    holds = commands[np.isin(commands["kind"], _HOLD_KINDS)]
    holds.sort(order="attempt_ns")
    times = np.maximum(ticks["control_ns"], actions["attempt_ns"])
    return holds, holds["attempt_ns"].searchsorted(times, "right")


def rejection_reasons(
    ticks: np.ndarray, commands: np.ndarray, actions: np.ndarray, *, overcurrent: np.ndarray | None
) -> np.ndarray:
    """每拍返回一个首要拒绝原因，空串表示回执完整且顺序正确。

    commands 包含拍间保持，actions 与 ticks 逐拍对应。手被禁用时传入 None。
    缺拍和部分提交本来就可能没有回执，因此优先保留产生它们的原因。
    """
    skipped = ticks["skip_reason"]
    stage = actions["stage"]
    arm_reasons = np.select(
        [
            actions["kind"] == b"",
            stage != b"complete",
            ~_arm_confirmed(ticks, actions),
            _arm_out_of_order(commands, actions),
        ],
        [
            np.where(skipped == b"", b"no_action", skipped),
            np.where(stage == b"", b"incomplete", stage),
            "arm_unconfirmed",
            "arm_receipt_order",
        ],
        default="",
    )
    if overcurrent is None:
        return np.where(arm_reasons != "", arm_reasons, "hand_disabled")
    hand_reasons = np.select(
        [overcurrent, _hand_out_of_order(actions), ~_hand_confirmed(actions)],
        ["overcurrent", "hand_receipt_order", "hand_unconfirmed"],
        default="",
    )
    return np.where(arm_reasons != "", arm_reasons, hand_reasons)


def _arm_confirmed(ticks, actions):
    published = actions["arm_published_ns"]
    return (
        (ticks["cutoff_ns"] <= actions["attempt_ns"])
        & (actions["attempt_ns"] <= published)
        & (published < actions["submit_by_ns"])
        & (actions["submit_by_ns"] <= actions["arm_expires_ns"])
        & (published <= actions["arm_taken_ns"])
        & (actions["arm_taken_ns"] <= actions["servo_started_ns"])
        & (actions["servo_started_ns"] < actions["arm_expires_ns"])
        & (actions["servo_started_ns"] <= actions["servo_returned_ns"])
        & actions["servo_ok"]
    )


def _hand_confirmed(actions):
    """当前 Raw 只允许首写成功，或 CRC 后第二次写入成功。"""
    start, retry = actions["sdk_started_ns"].T
    reply, second = actions["sdk_reply_ns"].T
    code, retry_code = actions["sdk_codes"].T
    confirmed = actions["hand_confirmed_ns"]
    first = (actions["hand_request_id"] > 0) & (start > 0) & (actions["arm_published_ns"] <= start) & (start <= reply)
    once = (code == 0) & (reply <= confirmed) & (retry == 0) & (second == 0) & (retry_code == -1)
    retried = (
        (code == feedback.COMMUNICATION_CRC_ERROR_CODE)
        & (reply <= retry)
        & (retry <= second)
        & (second <= confirmed)
        & (retry_code == 0)
    )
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
    """手部 RPC 同步返回，空拍与制动也不应让相邻位置提交重叠。"""
    positions = np.flatnonzero(actions["attempt_ns"] > 0)
    prev, curr = positions[:-1], positions[1:]
    overlap = actions["hand_confirmed_ns"][prev] > actions["attempt_ns"][curr]
    rejected = np.zeros(len(actions), dtype=bool)
    rejected[prev[overlap]] = rejected[curr[overlap]] = True
    return rejected


def overcurrent_mask(ticks: np.ndarray, actions: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """观测和控制可能用了两份手部反馈，任一份有过流都要排除本拍目标。"""
    warning = hand["overcurrent"] | hand["overcurrent_joint_mask"].any(axis=1)
    affected = actions["overcurrent"] | (actions["sdk_codes"] == feedback.OVERCURRENT_WARNING_CODE).any(axis=1)
    for field in ("hand_sequence", "control_hand_sequence"):
        seq = ticks[field]
        used = seq > 0
        affected[used] |= warning[seq[used] - hand["sequence"][0]]

    affected &= actions["kind"] != b""
    return affected


def match_warning_windows(stamps, ticks, actions, segment_breaks, hold_boundaries):
    """连续动作按前开后闭关联。断段不跨过空拍或保持，重叠区排除所有相关动作。"""
    control = ticks["control_ns"]
    valid = (actions["hand_confirmed_ns"] > 0) & (actions["servo_returned_ns"] > 0)
    end = np.maximum.reduce([ticks["cutoff_ns"], actions["hand_confirmed_ns"], actions["servo_returned_ns"]])
    start = control - 1
    adjacent = valid[1:] & valid[:-1] & ~segment_breaks
    start[1:] = np.where(adjacent, np.minimum(start[1:], end[:-1]), start[1:])
    holds, next_hold = hold_boundaries
    if len(holds):
        last = np.maximum.reduce([holds["attempt_ns"], holds["hand_confirmed_ns"], holds["servo_returned_ns"]])
        start = np.maximum(start, np.r_[0, np.maximum.accumulate(last)][next_hold])
        end = np.minimum(end, np.r_[holds["attempt_ns"], np.iinfo(np.int64).max][next_hold] - 1)
    lo, hi = stamps.searchsorted((start, end), "right")
    hits = valid & (hi > lo)
    # 同一个事件可能落在两条重叠的回执区间，或完全落在区间之外。
    counts = np.zeros(len(stamps) + 1, dtype=int)
    np.add.at(counts, lo[hits], 1)
    np.add.at(counts, hi[hits], -1)
    return hits, int(np.count_nonzero(counts.cumsum()[:-1] != 1))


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
