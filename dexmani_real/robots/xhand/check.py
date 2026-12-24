"""独立 XHand 检查。以写入后的新实测确认到位，并在停留期间继续检查反馈。"""

import time
from contextlib import ExitStack

import numpy as np

from dexmani_real.configs.devices.xhand import HandCheckConfig, XHandConfig
from dexmani_real.kinematics.robot_model import XHAND_DISTAL_JOINT_IDS, validate_hand_target
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import FeedbackUnavailable, OperationCancelled, RobotError
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS, TACTILE_SCALE_DIVISOR
from dexmani_real.robots.xhand.process import XHandProcess, cancel_check
from dexmani_real.robots.xhand.standstill import HAND_STABLE_SAMPLES
from dexmani_real.utils.timing import sample_is_fresh


class XHandCheck:
    """先核对整套动作，运行时默认只读首帧。"""

    def __init__(
        self, config: XHandConfig, settings: HandCheckConfig, *, move: bool = False, finger_id: int | None = None
    ):
        self.config, self.settings = config, settings
        if not self.config.enabled:
            raise ValueError("请先启用 hand.enabled")
        self.config.validate()
        self.finger_id = finger_id
        self.actions = action_sequence(self.config, self.settings) if move else []

    def run(self, cancel_requested) -> None:
        with ExitStack() as cleanup:
            hand = XHandProcess(self.config, motion=MotionAuthority(), strict_crc=True)
            cleanup.callback(hand.disconnect)
            try:
                initial = hand.connect(cancel_requested=cancel_requested)[0]
                print_feedback(initial, self.finger_id)
                if self.actions:
                    move_hand(hand, self.actions, self.settings, cancel_check(cancel_requested))
            except OperationCancelled as exc:
                # Ctrl+C 与断流或写入未确认可同时到达，不能把设备故障记成普通取消。
                if type(exc) is not OperationCancelled or not cancel_requested():
                    raise
            finally:
                # 过流已禁止继续写入，避免清理保持覆盖原始告警。
                if hand.write_attempted and not hand.overcurrent_latched:
                    hand.hold(mode="hold")
                    print("手部实测位置保持已获 SDK 确认")


def action_sequence(config: XHandConfig, settings: HandCheckConfig) -> list[tuple[str, np.ndarray]]:
    """在打开设备前校验整组手势，避免前半组已发送才发现后面的目标越界。"""
    settings.validate()
    home = config.home_qpos_rad
    targets = {"HOME": home, "palm": home}
    gestures = (("fist", settings.fist_qpos_deg), ("V", settings.v_qpos_deg), ("OK", settings.ok_qpos_deg))
    for name, degrees in gestures:
        try:
            targets[name] = validate_hand_target(np.deg2rad(degrees), config.qpos_min_rad, config.qpos_max_rad)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} 超出手部操作范围，{exc}") from exc
    return [(name, targets[name]) for name in ("HOME", "fist", "palm", "V", "OK", "HOME")]


def print_feedback(frame, finger_id: int | None) -> None:
    print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
    for channel in TACTILE_CHANNELS:
        stamps = frame[f"tactile_{channel}_timestamp_ns"]
        valid = [joint for joint, stamp in zip(XHAND_DISTAL_JOINT_IDS, stamps, strict=True) if stamp]
        print(f"{channel} 有触觉反馈的关节", valid)
    if finger_id is None:
        return
    index = XHAND_DISTAL_JOINT_IDS.index(finger_id)
    force = frame["tactile_aggregate"][index]
    dense = frame["tactile_dense"][index]
    units = f"(SDK / {TACTILE_SCALE_DIVISOR:g})"
    print(f"关节 {finger_id} 合力 {units}", force.tolist() if np.isfinite(force).all() else "不可用")
    if np.isfinite(dense).all():
        print(f"分布力 {len(dense)} 点，最大绝对值 {np.abs(dense).max():.3f} {units}")


def next_feedback(
    hand: XHandProcess, check_abort, *, after_ns: int = 0, deadline_ns: int | None = None
) -> tuple[int, np.ndarray]:
    """只接纳指定时间和最近读 CRC 之后的新查询，等待有界。"""
    expires_ns = (after_ns or time.monotonic_ns()) + hand.cfg.feedback_max_age_ns
    while True:
        check_abort()
        frame = hand.latest_feedback()[0]
        now = time.monotonic_ns()
        if deadline_ns is not None and now >= deadline_ns:
            raise TimeoutError("XHand 动作超时，未确认到位")
        if now >= expires_ns:
            raise FeedbackUnavailable("等待 XHand 新鲜反馈超时")
        if hand.overcurrent_latched:
            raise RobotError("XHand 反馈报告过流，停止动作")
        stamp = int(frame["timestamp_ns"])
        if stamp > max(after_ns, hand.feedback_after_ns) and sample_is_fresh(stamp, hand.cfg.feedback_max_age_s, now):
            return stamp, frame["qpos"]
        time.sleep(min(0.01, (expires_ns - now) / 1e9))


def move_hand(
    hand: XHandProcess, actions: list[tuple[str, np.ndarray]], settings: HandCheckConfig, check_abort
) -> None:
    for name, target in actions:
        print(f"→ {name} (deg)", np.rad2deg(target).round(2).tolist(), flush=True)
        deadline = time.monotonic_ns() + round(settings.action_timeout_s * 1e9)
        stamp, _ = next_feedback(hand, check_abort, deadline_ns=deadline)
        code = hand.submit(
            target,
            mode="direct",
            feedback_timestamp_ns=stamp,
            deadline_ns=min(deadline, stamp + hand.cfg.feedback_max_age_ns),
            check_abort=check_abort,
        )
        if code != 0:
            raise RobotError(f"XHand {name} 写入告警，SDK 返回 {code}")

        _confirm_position(hand, name, target, deadline, settings.dwell_s, check_abort)


def _confirm_position(
    hand: XHandProcess, name: str, target: np.ndarray, deadline: int, dwell_s: float, check_abort
) -> None:
    """只统计回执后、最近一次读错误之后的独立实测帧。"""
    tolerance = np.deg2rad(hand.cfg.home_tolerance_deg)
    previous = time.monotonic_ns()
    consecutive = 0
    while consecutive < HAND_STABLE_SAMPLES:
        stamp, measured = next_feedback(hand, check_abort, after_ns=previous, deadline_ns=deadline)
        if previous <= hand.feedback_after_ns:
            consecutive = 0
        previous = stamp
        error = np.max(np.abs(measured - target))
        consecutive = consecutive + 1 if error <= tolerance else 0
    print(f"  {name} 已到位，最大误差 {np.rad2deg(error):.2f}°", flush=True)

    # 停留期间仍须消费反馈，避免在通信已中断或目标已偏离时发送下一条手势。
    until = time.monotonic_ns() + round(dwell_s * 1e9)
    while stamp < until:
        stamp, measured = next_feedback(hand, check_abort, after_ns=stamp)
        if np.max(np.abs(measured - target)) > tolerance:
            raise RobotError(f"XHand {name} 停留期间偏离目标，停止动作")
