import time
import numpy as np
from dexmani_real.kinematics.robot_model import arm_reference_from_feedback
from dexmani_real.robots.errors import FeedbackUnavailable, HomePathRejected, HomeTimeout, OperationCancelled, RobotError
from dexmani_real.robots.standstill import (
    HAND_HOLD_TOLERANCE_RAD,
    HAND_STABLE_SAMPLES,
    HOME_POSITION_TOLERANCE_RAD,
    HandStandstillTracker,
    within_standstill_speed,
)
from dexmani_real.robots.xarm7.protocol import ARM_HOME_TIMEOUT_S, ArmRequest
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.utils import SERVICE_POLL_S, reject_if, require, require_value, sample_is_fresh

HAND_HOME_TIMEOUT_S = 10.0

def _hand_sample(robot):
    robot.motion.hand_safety.require_ready()
    frame = require_value(robot.read_hand(), "HOME hand feedback unavailable", FeedbackUnavailable)
    robot.hand_feedback_deadline_ns(int(frame["timestamp_ns"]))
    reject_if(frame["overcurrent"], "hand_home_overcurrent", FeedbackUnavailable)
    return frame

def _stopped_arm(robot):
    cfg = robot.arm_config
    sample = robot.arm.snapshot()
    qpos = arm_reference_from_feedback(sample["qpos"], cfg.joint_limit_lower, cfg.joint_limit_upper)
    if not sample_is_fresh(sample["timestamp_ns"], cfg.feedback_max_age_s, time.monotonic_ns()):
        raise FeedbackUnavailable("HOME arm feedback stale")
    require(within_standstill_speed(cfg, sample["qvel"]), "arm moved after standstill", OperationCancelled)
    return qpos, sample["qvel"]

def home_hand(robot, check) -> np.ndarray:
    cfg = robot.hand_config
    deadline_ns = time.monotonic_ns() + int(HAND_HOME_TIMEOUT_S * 1e9)
    target = cfg.home_qpos_rad
    tolerance_rad = np.deg2rad(cfg.home_tolerance_deg)
    tracker = None
    last_ns = 0

    while True:
        check()
        reject_if(time.monotonic_ns() >= deadline_ns, "hand HOME timeout", HomeTimeout)
        sample = _hand_sample(robot)
        observed_ns = time.monotonic_ns()
        reject_if(observed_ns >= deadline_ns, "hand HOME feedback exceeded deadline", HomeTimeout)

        sample_ns = int(sample["timestamp_ns"])
        reject_if(sample_ns < last_ns, "XHand clock moved backwards", FeedbackUnavailable)
        if sample_ns > last_ns:
            if tracker is not None:
                if np.max(np.abs(sample["qpos"] - target)) > tolerance_rad:
                    tracker.reset()
                elif tracker.observe(sample, observed_ns=observed_ns, dwell_from_receipt=True):
                    assert tracker.anchor is not None
                    return tracker.anchor

            if tracker is None or tracker.samples < HAND_STABLE_SAMPLES:
                _stopped_arm(robot)
                code = robot.hand.send_home(sample_ns, deadline_ns, check)
                reject_if(code == OVERCURRENT_WARNING_CODE, "hand_home_overcurrent", FeedbackUnavailable)
                if tracker is None:
                    tracker = HandStandstillTracker(cfg, time.monotonic_ns())
            last_ns = sample_ns
        time.sleep(SERVICE_POLL_S)

def _home_arm(robot, hand_anchor, cancel_epoch, check):
    cfg, hand_cfg = robot.arm_config, robot.hand_config
    deadline_ns = time.monotonic_ns() + int(ARM_HOME_TIMEOUT_S * 1e9)

    def check_motion():
        check()
        reject_if(time.monotonic_ns() >= deadline_ns, "arm HOME budget exhausted", HomeTimeout)
        if hand_anchor is not None:
            sample = _hand_sample(robot)
            moved = np.max(np.abs(sample["qpos"] - hand_anchor)) > HAND_HOLD_TOLERANCE_RAD
            reject_if(moved, "hand moved from its settled pose during arm HOME", FeedbackUnavailable)
            if not robot.motion.stop_signal.is_set():
                robot.arm.io.home_hand_stamp.value = int(sample["timestamp_ns"])

    check_motion()
    qpos, qvel = _stopped_arm(robot)
    home = np.asarray(cfg.home_qpos)
    if np.max(np.abs(qpos - home)) > HOME_POSITION_TOLERANCE_RAD:
        # 离线导入回位流程时无需加载 Ruckig。
        from dexmani_real.robots.xarm7.trajectory import plan_home

        samples = plan_home(cfg, qpos, qvel, check_motion)
        for i, point in enumerate(samples):
            if i % 64 == 0:
                check_motion()
            require(
                robot.fk.in_workspace(point, robot.eef_bounds_m),
                f"HOME sample {i} outside workspace",
                HomePathRejected,
            )

        def execution_service():
            return robot.service_feedback() if robot.motion.stop_signal.is_set() else check_motion()

        max_age_s = hand_cfg.feedback_max_age_s if hand_anchor is not None else None
        robot.arm.prepare(
            cancel_epoch,
            service=execution_service,
            home=ArmRequest(deadline_ns, samples, max_age_s),
        )

    check_motion()
    qpos, _ = _stopped_arm(robot)
    check_motion()
    reject_if(
        np.max(np.abs(qpos - home)) > HOME_POSITION_TOLERANCE_RAD,
        "arm HOME target not confirmed",
        FeedbackUnavailable,
    )

def home_robot(robot, *, cancel_epoch: int):
    """先确认初始停稳，回位期间轮询运动授权，退出时确认最终停止。"""
    def check():
        reject_if(robot.operation_cancelled(cancel_epoch), "HOME cancelled", OperationCancelled)

    def stop(mode):
        try:
            robot.stop(mode=mode)
        except Exception as exc:
            raise RobotError(f"HOME {mode} stop unconfirmed: {exc}") from exc

    stop("home")
    try:
        check()
        start, _ = _stopped_arm(robot)
        require(
            robot.fk.in_workspace(start, robot.eef_bounds_m),
            "HOME start outside workspace",
            HomePathRejected,
        )
        anchor = home_hand(robot, check) if robot.hand_config.enabled else None
        _home_arm(robot, anchor, cancel_epoch, check)
    except KeyboardInterrupt:
        robot.motion.request_emergency_stop()
        raise
    finally:
        stop("hold")
