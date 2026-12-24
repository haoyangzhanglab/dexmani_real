"""先手后臂回位，核对关节限位、反馈时效和实测停稳。"""

import logging
import time
from collections.abc import Callable

import numpy as np

from dexmani_real.kinematics.robot_model import PositionLimitError, arm_reference_from_feedback
from dexmani_real.robots import commands
from dexmani_real.robots.xarm7.protocol import HOME_POSITION_TOLERANCE_RAD
from dexmani_real.robots.xhand.standstill import HAND_HOLD_TOLERANCE_RAD, HAND_STABLE_SAMPLES, HandStandstillTracker
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger(__name__)
ARM_HOME_TIMEOUT_S = 60.0
HAND_HOME_TIMEOUT_S = 10.0


class HomePathRejected(ValueError):
    """机械臂回位轨迹超出运动约束。"""


def _plan_home(cfg, q, v, check):
    """检查回位轨迹的关节位置极值，按伺服周期生成参考点。"""
    from dexmani_real.robots.xarm7.trajectory import calculate_home_trajectory, validate_extrema

    check()
    if np.any(np.abs(v) > cfg.home_speed_rad_per_s):
        raise HomePathRejected("HOME initial velocity exceeds its motion limit")
    trajectory = calculate_home_trajectory(cfg, q, v)
    check()
    if trajectory.duration > ARM_HOME_TIMEOUT_S:
        raise commands.HomeTimeout("HOME trajectory exceeds motion budget")
    try:
        validate_extrema(trajectory, q, np.asarray(cfg.joint_limit_lower), np.asarray(cfg.joint_limit_upper))
    except PositionLimitError as exc:
        raise HomePathRejected(str(exc)) from exc

    count = round(trajectory.duration * cfg.servo_hz)
    samples = np.array([trajectory.at_time(i / cfg.servo_hz)[0] for i in range(count + 1)])
    samples[-1] = cfg.home_qpos
    check()
    logger.info("HOME 轨迹已生成，共 %d 个伺服参考点。", len(samples))
    return samples


def _hand_sample(robot):
    robot.motion.hand_safety.require_ready()
    frame = robot.read_hand()
    if frame is None or not sample_is_fresh(
        frame["timestamp_ns"][0], robot.hand_config.feedback_max_age_s, time.monotonic_ns()
    ):
        raise commands.FeedbackUnavailable("HOME hand feedback unavailable/stale")
    if frame["overcurrent"][0]:
        raise commands.HandOvercurrent("hand_home_overcurrent")
    return frame[0]


def _stopped_arm(robot):
    cfg = robot.arm_config
    row = robot.arm.snapshot()[0]
    q = arm_reference_from_feedback(row["qpos"], cfg.joint_limit_lower, cfg.joint_limit_upper)
    if not sample_is_fresh(row["timestamp_ns"], cfg.feedback_max_age_s, time.monotonic_ns()):
        raise commands.FeedbackUnavailable("HOME arm feedback stale")
    if not cfg.within_standstill_speed(row["qvel"]):
        raise commands.OperationCancelled("arm moved after standstill")
    return q, row["qvel"]


def home_hand(robot, check) -> np.ndarray:
    """执行 XHand 回位，返回确认稳定的关节姿态。"""
    cfg = robot.hand_config
    deadline = time.monotonic_ns() + int(HAND_HOME_TIMEOUT_S * 1e9)
    target = robot.hand_home_qpos
    tolerance = np.deg2rad(cfg.home_tolerance_deg)
    tracker = HandStandstillTracker(cfg)
    last = 0
    first_home_ns: int | None = None
    while True:
        check()
        if time.monotonic_ns() >= deadline:
            raise commands.HomeTimeout("hand HOME position and standstill not confirmed")
        sample = _hand_sample(robot)
        observed_ns = time.monotonic_ns()
        if observed_ns >= deadline:
            raise commands.HomeTimeout("hand HOME feedback exceeded deadline")
        stamp = int(sample["timestamp_ns"])
        after_ns = robot.hand.strict_after_ns
        if stamp <= after_ns or stamp < last:
            tracker.reset()
        elif stamp > last:
            if first_home_ns is not None and np.max(np.abs(sample["qpos"] - target)) <= tolerance:
                if tracker.observe(
                    sample, after_ns=max(after_ns, first_home_ns), observed_ns=observed_ns, dwell_from_receipt=True
                ):
                    assert tracker.anchor is not None
                    return tracker.anchor
            else:
                tracker.reset()
            if tracker.samples < HAND_STABLE_SAMPLES:
                _stopped_arm(robot)
                robot.send_hand_home(feedback_timestamp_ns=stamp, deadline_ns=deadline, check_abort=check)
                if first_home_ns is None:
                    first_home_ns = time.monotonic_ns()
            last = stamp
        time.sleep(0.005)


def _home_arm(robot, hand_anchor, cancel_epoch, check):
    """机械臂回位期间监测手部保持状态，最后核实机械臂位置和速度。"""
    cfg, hand_cfg = robot.arm_config, robot.hand_config
    deadline = time.monotonic_ns() + int(ARM_HOME_TIMEOUT_S * 1e9)
    published_hand_stamp = 0

    def check_motion():
        nonlocal published_hand_stamp
        check()
        if time.monotonic_ns() >= deadline:
            raise commands.HomeTimeout("arm HOME budget exhausted")
        if hand_anchor is not None:
            sample = _hand_sample(robot)
            if int(sample["timestamp_ns"]) <= robot.hand.strict_after_ns:
                raise commands.FeedbackUnavailable("HOME hand feedback pending after CRC or unconfirmed write")
            if np.max(np.abs(sample["qpos"] - hand_anchor)) > HAND_HOLD_TOLERANCE_RAD:
                raise commands.FeedbackUnavailable("hand moved from its settled pose during arm HOME")
            stamp = int(sample["timestamp_ns"])
            if stamp > published_hand_stamp and not robot.motion.stop_signal.is_set():
                robot.arm.publish_home_hand_stamp(stamp)
                published_hand_stamp = stamp

    check_motion()
    q, v = _stopped_arm(robot)
    home = np.asarray(cfg.home_qpos)
    if np.max(np.abs(q - home)) > HOME_POSITION_TOLERANCE_RAD:
        samples = _plan_home(cfg, q, v, check_motion)

        def execution_service():
            # 取消收尾时只服务反馈和设备故障。
            if robot.motion.stop_signal.is_set():
                robot.service_feedback()
            else:
                check_motion()

        robot.arm.home(
            cancel_epoch,
            samples=samples,
            hand_max_age_s=hand_cfg.feedback_max_age_s if hand_anchor is not None else None,
            service=execution_service,
            deadline_ns=deadline,
        )
    check_motion()
    current = robot.arm.snapshot()[0]
    check()
    now_ns = time.monotonic_ns()
    if now_ns >= deadline:
        raise commands.HomeTimeout("arm HOME feedback exceeded deadline")
    if (
        not sample_is_fresh(current["timestamp_ns"], cfg.feedback_max_age_s, now_ns)
        or np.max(np.abs(current["qpos"] - home)) > HOME_POSITION_TOLERANCE_RAD
        or not cfg.within_standstill_speed(current["qvel"])
    ):
        raise commands.FeedbackUnavailable("arm HOME position/standstill not confirmed")


def home_robot(robot, *, cancel_epoch: int, poll_operator: Callable[[], bool] | None = None):
    """先确认初始停稳，回位期间轮询运动授权，退出时确认最终停止。"""

    def check():
        if robot.operation_cancelled(cancel_epoch, poll_operator):
            raise commands.OperationCancelled("HOME cancelled")

    try:
        robot.stop(mode="home")
    except Exception as exc:
        raise commands.RobotError(f"HOME initial stop could not be confirmed: {exc}") from exc
    fatal = False
    try:
        check()
        hand_anchor = home_hand(robot, check) if robot.hand_config.enabled else None
        _home_arm(robot, hand_anchor, cancel_epoch, check)
    except BaseException as exc:
        fatal = not isinstance(exc, (commands.OperationCancelled, HomePathRejected))
        if isinstance(exc, KeyboardInterrupt):
            robot.motion.request_emergency_stop()
        raise
    finally:
        try:
            robot.stop()
        except Exception as exc:
            # 仅在本次操作已有不可恢复的错误时保留原异常。
            if not fatal:
                raise commands.RobotError(f"HOME stop could not be confirmed: {exc}") from exc
            logger.exception("HOME stop also failed")
