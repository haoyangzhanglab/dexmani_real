import time
from collections.abc import Callable
import numpy as np
from dexmani_real.kinematics.robot_model import arm_reference_from_feedback
from dexmani_real.robots import commands
from dexmani_real.robots.xarm7.protocol import ARM_HOME_TIMEOUT_S, HOME_POSITION_TOLERANCE_RAD, ArmRequest
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.robots.xhand.protocol import HAND_HOLD_TOLERANCE_RAD, HAND_STABLE_SAMPLES, HandStandstillTracker
from dexmani_real.utils import reject_if, require, sample_is_fresh

HAND_HOME_TIMEOUT_S = 10.0

def _hand_sample(robot):
    robot.motion.hand_safety.require_ready()
    frame = robot.read_hand()
    if frame is None:
        raise commands.FeedbackUnavailable("HOME hand feedback unavailable")
    robot.hand_feedback_deadline_ns(int(frame["timestamp_ns"]))
    reject_if(frame["overcurrent"], "hand_home_overcurrent", commands.HandOvercurrent)
    return frame

def _stopped_arm(robot):
    cfg, row = robot.arm_config, robot.arm.snapshot()
    q = arm_reference_from_feedback(row["qpos"], cfg.joint_limit_lower, cfg.joint_limit_upper)
    if not sample_is_fresh(row["timestamp_ns"], cfg.feedback_max_age_s, time.monotonic_ns()):
        raise commands.FeedbackUnavailable("HOME arm feedback stale")
    require(cfg.within_standstill_speed(row["qvel"]), "arm moved after standstill", commands.OperationCancelled)
    return q, row["qvel"]

def home_hand(robot, check) -> np.ndarray:
    cfg, deadline = robot.hand_config, time.monotonic_ns() + int(HAND_HOME_TIMEOUT_S * 1e9)
    target, tolerance = cfg.home_qpos_rad, np.deg2rad(cfg.home_tolerance_deg)
    tracker, last = None, 0
    while True:
        check()
        reject_if(time.monotonic_ns() >= deadline, "hand HOME timeout", commands.HomeTimeout)
        sample, observed_ns = _hand_sample(robot), time.monotonic_ns()
        reject_if(observed_ns >= deadline, "hand HOME feedback exceeded deadline", commands.HomeTimeout)
        stamp = int(sample["timestamp_ns"])
        reject_if(stamp < last, "XHand clock moved backwards", commands.FeedbackUnavailable)
        if stamp > last:
            if tracker is not None:
                if np.max(np.abs(sample["qpos"] - target)) > tolerance:
                    tracker.reset()
                elif tracker.observe(sample, observed_ns=observed_ns, dwell_from_receipt=True):
                    assert tracker.anchor is not None
                    return tracker.anchor
            if tracker is None or tracker.samples < HAND_STABLE_SAMPLES:
                _stopped_arm(robot)
                code = robot.hand.send_home(stamp, deadline, check)
                reject_if(code == OVERCURRENT_WARNING_CODE, "hand_home_overcurrent", commands.HandOvercurrent)
                if tracker is None:
                    tracker = HandStandstillTracker(cfg, time.monotonic_ns())
            last = stamp
        time.sleep(0.005)

def _home_arm(robot, hand_anchor, cancel_epoch, check):
    cfg, hand_cfg = robot.arm_config, robot.hand_config
    deadline = time.monotonic_ns() + int(ARM_HOME_TIMEOUT_S * 1e9)

    def check_motion():
        check()
        reject_if(time.monotonic_ns() >= deadline, "arm HOME budget exhausted", commands.HomeTimeout)
        if hand_anchor is not None:
            sample = _hand_sample(robot)
            if np.max(np.abs(sample["qpos"] - hand_anchor)) > HAND_HOLD_TOLERANCE_RAD:
                raise commands.FeedbackUnavailable("hand moved from its settled pose during arm HOME")
            stamp = int(sample["timestamp_ns"])
            if not robot.motion.stop_signal.is_set():
                robot.arm.io.home_hand_stamp.value = stamp

    check_motion()
    q, v = _stopped_arm(robot)
    home = np.asarray(cfg.home_qpos)
    if np.max(np.abs(q - home)) > HOME_POSITION_TOLERANCE_RAD:
        from dexmani_real.robots.xarm7.trajectory import plan_home
        samples = plan_home(cfg, q, v, check_motion)

        def execution_service():
            if robot.motion.stop_signal.is_set():  # 取消收尾时只服务反馈和设备故障。
                return robot.service_feedback()
            check_motion()

        max_age = hand_cfg.feedback_max_age_s if hand_anchor is not None else None
        robot.arm.prepare(cancel_epoch, service=execution_service, home=ArmRequest(deadline, samples, max_age))
    check_motion()
    q, _ = _stopped_arm(robot)
    check_motion()
    if np.max(np.abs(q - home)) > HOME_POSITION_TOLERANCE_RAD:
        raise commands.FeedbackUnavailable("arm HOME target not confirmed")

def home_robot(robot, *, cancel_epoch: int, poll_operator: Callable[[], bool] | None = None):
    """先确认初始停稳，回位期间轮询运动授权，退出时确认最终停止。"""
    def check():
        reject_if(robot.operation_cancelled(cancel_epoch, poll_operator), "HOME cancelled", commands.OperationCancelled)

    try:
        robot.stop(mode="home")
    except Exception as exc:
        raise commands.RobotError(f"HOME initial stop could not be confirmed: {exc}") from exc
    try:
        check()
        anchor = home_hand(robot, check) if robot.hand_config.enabled else None
        _home_arm(robot, anchor, cancel_epoch, check)
    except KeyboardInterrupt:
        robot.motion.request_emergency_stop()
        raise
    finally:
        try:
            robot.stop()
        except Exception as exc:
            raise commands.RobotError(f"HOME stop unconfirmed: {exc}") from exc
