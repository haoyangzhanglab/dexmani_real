import time
import numpy as np
from dexmani_real.calibration.io import load_home_plane
from dexmani_real.kinematics.home_collision import LIFT_HEIGHTS_M, HomeTable, TableRisk, UnsafePath
from dexmani_real.kinematics.robot_model import arm_reference_from_feedback
from dexmani_real.robots.errors import FeedbackUnavailable, HomePathRejected, HomeTimeout, OperationCancelled, RobotError
from dexmani_real.robots.standstill import (
    HAND_HOLD_TOLERANCE_RAD,
    HAND_STABLE_SAMPLES,
    HAND_STANDSTILL_DWELL_NS,
    HOME_POSITION_TOLERANCE_RAD,
    STANDSTILL_DWELL_S,
    HandStandstillTracker,
    within_standstill_speed,
)
from dexmani_real.robots.xarm7.protocol import ARM_HOME_TIMEOUT_S, ArmRequest, HomeSegment
from dexmani_real.robots.xhand.feedback import OVERCURRENT_WARNING_CODE
from dexmani_real.utils import SERVICE_POLL_S, logger, reject_if, require, require_value, sample_is_fresh

HAND_HOME_TIMEOUT_S = 10.0

def _hand_sample(robot):
    robot.motion.hand_safety.require_ready()
    frame = require_value(robot.read_hand(), "HOME hand feedback unavailable", FeedbackUnavailable)
    robot.hand_feedback_deadline_ns(int(frame["timestamp_ns"]))
    reject_if(frame["overcurrent"], "hand_home_overcurrent", FeedbackUnavailable)
    return frame

def _stopped_arm(robot, start=None):
    cfg = robot.arm_config
    sample = robot.arm.snapshot()
    qpos = arm_reference_from_feedback(sample["qpos"], cfg.joint_limit_lower, cfg.joint_limit_upper)

    if not sample_is_fresh(sample["timestamp_ns"], cfg.feedback_max_age_s, time.monotonic_ns()):
        raise FeedbackUnavailable("HOME arm feedback stale")
    require(within_standstill_speed(cfg, sample["qvel"]), "arm moved after standstill", OperationCancelled)

    if start is not None:
        require(
            np.max(np.abs(qpos - start)) <= cfg.standstill_position_tolerance_rad,
            "HOME arm moved since planning", FeedbackUnavailable,
        )
        require(
            robot.fk.in_workspace(qpos, robot.eef_bounds_m),
            "HOME arm outside workspace", FeedbackUnavailable,
        )
    return qpos, sample["qvel"]

def home_hand(robot, check, table, start, bounds) -> np.ndarray:
    cfg = robot.hand_config
    low, high = bounds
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
            require(
                ((low <= sample["qpos"]) & (sample["qpos"] <= high)).all(),
                "hand left the checked HOME sweep", FeedbackUnavailable,
            )
            q, _ = _stopped_arm(robot, start)
            _check_clearance(table, q, sample["qpos"])

            if tracker is not None:
                if np.max(np.abs(sample["qpos"] - target)) > tolerance_rad:
                    tracker.reset()
                elif tracker.observe(sample, observed_ns=observed_ns, dwell_from_receipt=True):
                    return sample["qpos"].copy()

            if tracker is None or tracker.samples < HAND_STABLE_SAMPLES:
                check()
                code = robot.hand.send_home(sample_ns, deadline_ns, check)
                reject_if(code == OVERCURRENT_WARNING_CODE, "hand_home_overcurrent", FeedbackUnavailable)
                if tracker is None:
                    tracker = HandStandstillTracker(cfg, time.monotonic_ns())
            last_ns = sample_ns

        time.sleep(SERVICE_POLL_S)

def _stationary_hand(robot, check):
    if not robot.hand_config.enabled:
        return robot.hand_config.home_qpos_rad

    # 保持回执确认写入，之后连续实测才确认手已停稳。
    start_ns = time.monotonic_ns()
    tracker = HandStandstillTracker(robot.hand_config, start_ns)
    while True:
        check()
        sample = _hand_sample(robot)
        now_ns = time.monotonic_ns()
        reject_if(now_ns - start_ns >= HAND_HOME_TIMEOUT_S * 1e9, "HOME hand not stationary", HomeTimeout)
        if tracker.observe(sample, observed_ns=now_ns):
            return sample["qpos"].copy()
        time.sleep(SERVICE_POLL_S)

def _check_clearance(table, q, hand):
    clearance_m = table.clearance(q, hand)
    require(
        clearance_m >= table.margin,
        f"HOME measured clearance {1000 * clearance_m:.2f} mm", FeedbackUnavailable,
    )

class HomePlanner:
    """抬升前须确认整条路径可行。停稳后用实测姿态复核剩余段。"""

    def __init__(self, robot, table, check):
        self.robot, self.table, self.check = robot, table, check
        self.arm, self.hand = robot.arm_config, robot.hand_config

        self.final = np.asarray(self.arm.home_qpos)
        self.opened = self.hand.home_qpos_rad
        self.tolerance = np.deg2rad(self.hand.home_tolerance_deg) if self.hand.enabled else 0.0

    def arm_segment(self, q, v, hand, *, lift_target=None, preview=False):
        # 离线读取 Raw 不需要 Ruckig。
        from dexmani_real.robots.xarm7.trajectory import plan_home

        if lift_target is None and np.max(np.abs(q - self.final)) <= HOME_POSITION_TOLERANCE_RAD:
            return None

        # 预检时手指尚未到位，执行前则只需覆盖实测手形的保持误差。
        tolerance_rad = self.tolerance if preview else HAND_HOLD_TOLERANCE_RAD
        if not self.hand.enabled:
            tolerance_rad = 0.0

        motion = plan_home(self.arm, q, v, self.check, lift_target=lift_target)
        self.table.check_path(
            self.robot.fk, self.robot.eef_bounds_m, motion, hand, tolerance_rad, self.check,
            lift=lift_target is not None,
        )
        return HomeSegment(
            q, hand, self.table.plane, self.table.margin, motion.curve.duration,
            hand_max_age_s=self.hand.feedback_max_age_s if self.hand.enabled else None,
            lift_target=lift_target,
        )

    def finger_bounds(self, hand):
        # 异步回位的完整关节区间，包括手形保持误差与到位容差。
        low = np.minimum(hand - HAND_HOLD_TOLERANCE_RAD, self.opened - self.tolerance)
        high = np.maximum(hand + HAND_HOLD_TOLERANCE_RAD, self.opened + self.tolerance)
        return low, high

    def preview_return(self, q, v, hand):
        self.check()
        clearance_m = self.table.clearance(q, hand)
        require(
            clearance_m > 0,
            f"HOME initial table contact {clearance_m * 1000:.2f} mm", HomePathRejected,
        )
        if clearance_m < self.table.margin:
            raise TableRisk("HOME start below clearance")

        if self.hand.enabled:
            self.table.check_fingers(q, *self.finger_bounds(hand), self.table.margin, self.check)
        return self.arm_segment(q, v, self.opened, preview=True)

    def select(self, q, v, hand):
        require(
            self.robot.fk.in_workspace(q, self.robot.eef_bounds_m),
            "HOME start outside workspace", HomePathRejected,
        )

        try:
            return None, self.preview_return(q, v, hand)
        except TableRisk as exc:
            reasons = [str(exc)]

        for dz_m in LIFT_HEIGHTS_M:
            self.check()
            try:
                target = self.table.lift_target(
                    self.robot.fk, q, dz_m,
                    self.arm.joint_limit_lower, self.arm.joint_limit_upper, self.check,
                )
                lift = self.arm_segment(q, v, hand, lift_target=target)
                final = self.preview_return(target, np.zeros_like(v), hand)
            except (UnsafePath, HomePathRejected) as exc:
                reasons.append(f"+{dz_m * 100:.0f} cm: {exc}")
                continue

            logger.info("HOME 直达路径净距不足，保持手形沿基座 +Z 抬升 %.0f cm 后回位", dz_m * 100)
            return lift, final

        raise HomePathRejected("HOME 无安全路径 " + " / ".join(reasons))

def _require_budget(deadline_ns, *segments, hand_pending=False):
    # 到位和 SDK 停止后都要等待实测停稳，每段预留两次驻留时间。
    seconds = sum(s.duration_s + 2 * STANDSTILL_DWELL_S for s in segments if s is not None)
    hand_ns = HAND_STANDSTILL_DWELL_NS if hand_pending else 0
    reject_if(
        time.monotonic_ns() + int(seconds * 1e9) + hand_ns >= deadline_ns,
        "HOME path exceeds remaining budget", HomeTimeout,
    )

def _execute_arm(planner: HomePlanner, segment: HomeSegment, *, cancel_epoch: int, deadline_ns: int):
    robot, table, check = planner.robot, planner.table, planner.check
    hand = segment.hand
    cfg = robot.arm_config
    lift = segment.lift_target is not None
    target = segment.lift_target if lift else np.asarray(cfg.home_qpos)
    minimum_m = min(table.margin, table.clearance(segment.start, hand)) if lift else table.margin
    last_pair = None

    def monitor():
        nonlocal minimum_m, last_pair
        check()
        if not robot.hand_config.enabled:
            return

        sample = _hand_sample(robot)
        moved = np.max(np.abs(sample["qpos"] - hand)) > HAND_HOLD_TOLERANCE_RAD
        reject_if(moved, "hand moved from its settled pose during arm HOME", FeedbackUnavailable)

        # 臂进程使用固定手形。父进程用实测手形复核后才续期。
        arm = robot.arm.snapshot()
        hand_ns = int(sample["timestamp_ns"])
        pair = int(arm["timestamp_ns"]), hand_ns
        if pair != last_pair:
            clearance_m = table.clearance(arm["qpos"], sample["qpos"])
            require(
                clearance_m > 0 and clearance_m >= minimum_m - 1e-10,
                "HOME measured hand clearance", FeedbackUnavailable,
            )
            minimum_m = min(clearance_m, table.margin)
            last_pair = pair
        robot.arm.io.home_hand_stamp.value = hand_ns

    monitor()
    _stopped_arm(robot, segment.start)
    _require_budget(deadline_ns, segment)
    robot.arm.prepare(cancel_epoch, service=monitor, home=ArmRequest(deadline_ns, segment))

    # SDK 停止回执不能证明机械臂已停稳。
    robot.arm.wait_physical_stop(service=monitor, deadline_ns=deadline_ns)
    monitor()
    q, v = _stopped_arm(robot)
    require(
        np.max(np.abs(q - target)) <= HOME_POSITION_TOLERANCE_RAD,
        "HOME target not confirmed", FeedbackUnavailable,
    )
    if lift:
        dz_m = robot.fk.forward(q)[2, 3] - robot.fk.forward(segment.start)[2, 3]
        require(
            min(abs(dz_m - h) for h in LIFT_HEIGHTS_M) <= 0.001,
            "HOME lift height not confirmed", FeedbackUnavailable,
        )
    _check_clearance(table, q, hand)
    return q, v

def home_robot(robot, *, cancel_epoch: int):
    """仅手动 HOME 依赖桌面标定和碰撞网格。"""

    def stop():
        try:
            robot.stop(mode="hold")
        except Exception as exc:
            raise RobotError(f"HOME stop unconfirmed: {exc}") from exc

    stop()
    try:
        deadline_ns = time.monotonic_ns() + int(ARM_HOME_TIMEOUT_S * 1e9)

        def check():
            reject_if(robot.operation_cancelled(cancel_epoch), "HOME cancelled", OperationCancelled)
            reject_if(time.monotonic_ns() >= deadline_ns, "HOME budget exhausted", HomeTimeout)

        check()
        try:
            plane = load_home_plane(robot.environment.calibration_root, robot.table_config)
            table = HomeTable(plane, robot.environment.home_table_clearance_m)
        except (OSError, ImportError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise HomePathRejected(f"HOME 桌面标定或碰撞模型不可用 {exc}") from exc

        hand = _stationary_hand(robot, check)
        q, v = _stopped_arm(robot)
        planner = HomePlanner(robot, table, check)
        lift, final = planner.select(q, v, hand)
        check()
        _require_budget(deadline_ns, lift, final, hand_pending=robot.hand_config.enabled)
        _stopped_arm(robot, q)

        if lift is not None:
            q, v = _execute_arm(planner, lift, cancel_epoch=cancel_epoch, deadline_ns=deadline_ns)
            if robot.hand_config.enabled:
                hand = _hand_sample(robot)["qpos"].copy()
            final = planner.preview_return(q, v, hand)

        if robot.hand_config.enabled:
            check()
            _require_budget(deadline_ns, final, hand_pending=True)
            current = _hand_sample(robot)["qpos"]
            require(
                np.max(np.abs(current - hand)) <= HAND_HOLD_TOLERANCE_RAD,
                "hand moved after planning", FeedbackUnavailable,
            )

            hand = home_hand(robot, check, table, q, planner.finger_bounds(hand))
            q, v = _stopped_arm(robot, q)
            _check_clearance(table, q, hand)
            final = planner.arm_segment(q, v, hand)

        if final is not None:
            _execute_arm(planner, final, cancel_epoch=cancel_epoch, deadline_ns=deadline_ns)

        check()
        q, _ = _stopped_arm(robot)
        if robot.hand_config.enabled:
            hand = _hand_sample(robot)["qpos"]
            require(
                np.max(np.abs(hand - planner.opened)) <= planner.tolerance,
                "hand HOME not confirmed", FeedbackUnavailable,
            )
        _check_clearance(table, q, hand)
        require(
            np.max(np.abs(q - planner.final)) <= HOME_POSITION_TOLERANCE_RAD,
            "arm HOME not confirmed", FeedbackUnavailable,
        )
    except UnsafePath as exc:
        raise HomePathRejected(str(exc)) from exc
    except KeyboardInterrupt:
        robot.motion.request_emergency_stop()
        raise
    finally:
        stop()
