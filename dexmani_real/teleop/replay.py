"""回放一段连续的 Raw 臂手目标，结束后等待操作员回位或退出。"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import RealConfig
from dexmani_real.control.collision import FingerCollisions
from dexmani_real.control.homing import home_collision_model, home_robot
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import (
    COMMAND_LEASE_NS,
    HandOvercurrent,
    OperationCancelled,
    RobotCommand,
    RobotError,
    check_target_steps,
    target_speeds,
)
from dexmani_real.devices.robot import Robot
from dexmani_real.devices.state import RobotState
from dexmani_real.geometry.kinematics import ArmFK, HandFK
from dexmani_real.geometry.robot_model import ARM_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.schema import interruption_reason
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils.timing import sampling_clock_ns

logger = logging.getLogger(__name__)
ENDPOINT_DWELL_NS = 500_000_000


@dataclass
class Trajectory:
    control_hz: float
    targets: np.ndarray  # 每行一次完整提交，臂关节在前，手关节在后。
    raw_start_row: int

    def check_start(self, state: RobotState) -> None:
        """回放入口已要求启用 XHand，执行前对照两台设备的新鲜实测状态。"""
        assert state.hand is not None
        initial = np.concatenate((state.arm["qpos"][0], state.hand["qpos"][0]))
        if np.any(np.abs(initial - self.targets[0]) > np.deg2rad(10)):
            raise ValueError("start differs by more than 10 degrees; position the robot before replay")


def _intervals(mask, start):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    return ", ".join(f"[{a + start}, {b + start})" for a, b in edges)


def _review_geometry(runtime: RealConfig, targets, measured, start) -> None:
    """离散关节样本的风险提示。HOME 裕量和名义工作区不作为关节策略的硬限位。"""
    fingers, fk = FingerCollisions(HandFK()), ArmFK()
    margin = runtime.arm.homing.collision_margin_m
    model = home_collision_model(runtime.environment, margin)
    bounds = runtime.environment.workspace.as_array()
    logger.info("离线复核离散姿态，整机采用 HOME 余量 %.1f mm。不能据此判定连续运动安全。", margin * 1000)
    for label, values in (("提交目标", targets), ("同拍实测", measured)):
        xyz = fk.forward_batch(values[:, :ARM_DOF])[:, :3, 3]
        outside = ((xyz < bounds[:, 0]) | (xyz > bounds[:, 1])).any(axis=1)
        hits = {"末端超出名义工作区": outside}
        for i, q in enumerate(values):
            arm, hand = q[:ARM_DOF], q[ARM_DOF:]
            for reason in (fingers.first_intersection(hand), model.rejection(arm, hand)):
                if reason:
                    if reason not in hits:
                        hits[reason] = np.zeros(len(values), dtype=bool)
                    hits[reason][i] = True
        for reason, mask in hits.items():
            if mask.any():
                logger.warning("%s · %s · %d 行 %s", label, reason, mask.sum(), _intervals(mask, start))
    error = np.rad2deg(np.abs(targets - measured))
    logger.info("目标与同拍实测最大关节差，臂 %.2f°，手 %.2f°", error[:, :ARM_DOF].max(), error[:, ARM_DOF:].max())


def load_trajectory(
    episode_path: str | Path, runtime: RealConfig, *, segment: int | None = None, review: bool = False
) -> Trajectory:
    """读取整段已提交目标，在连接设备前核对操作限位。"""
    if not runtime.hand.enabled:
        raise ValueError("replay requires XHand")
    with RawReader(episode_path) as reader:
        source = reader.source_metadata()
        if issue := interruption_reason(source):
            raise ValueError(f"{reader.path}: {issue}")
        hz = reader.control_hz
        runtime.validate_robot(hand_target_hz=hz)
        timing = reader.read_timing(source_clocks=("arm_ns", "hand_ns") if review else ())
        segments = reader.segments
        if segment is None and len(segments) == 1:
            segment = 0
        if segment is None or not 0 <= segment < len(segments):
            choices = "; ".join(
                f"{i}: rows [{start}, {end}) ({end - start} rows)" for i, (start, end) in enumerate(segments)
            )
            raise ValueError(f"select one continuous segment with --segment (zero-based): {choices}")
        start, end = segments[segment]
        targets, submitted = reader.read_actions(timing, start=start, stop=end)
        events = reader.read_action_events(timing)
        if review:
            measured = np.column_stack((reader["arm_qpos"][start:end], reader["hand_qpos"][start:end]))
            if not np.isfinite(measured).all():
                raise ValueError("nonfinite measured joints in replay segment")
    missing = np.flatnonzero(~submitted)
    if missing.size:
        raise ValueError(f"replay requires a submitted target at row {start + missing[0]}")
    # 只核对选中段，拒绝整段以免跨过问题行拼接轨迹。
    for issue, mask in (("XHand overcurrent", events.overcurrent), ("arm goal not taken", events.arm_taken_ns == 0)):
        if (selected := mask[start:end]).any():
            raise ValueError(f"replay {issue} at row {start + selected.argmax()}")
    lower = np.r_[runtime.arm.joint_limit_lower, runtime.hand.qpos_min_rad]
    upper = np.r_[runtime.arm.joint_limit_upper, runtime.hand.qpos_max_rad]
    outside = (targets < lower) | (targets > upper)
    if outside.any():
        row, joint = np.unravel_index(outside.argmax(), outside.shape)
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        raise ValueError(
            f"replay target at row {start + row}: {name}={targets[row, joint]} outside "
            f"[{lower[joint]}, {upper[joint]}] rad"
        )
    check_target_steps(
        np.diff(targets, axis=0),
        target_speeds(runtime.arm, runtime.hand),
        dt_s=sampling_clock_ns(hz) * 1e-9,
        first_row=start + 1,
    )
    taken = events.arm_taken_ns[start:end]
    logger.info(
        "回放预检 %s · %s/%s · 段 %d 行 [%d, %d) · %.2f Hz · 标称首末间隔 %.3f s · 臂目标已取走 %d，未知 %d",
        source["collection_source"],
        source["termination_reason"],
        source["final_termination_reason"],
        segment,
        start,
        end,
        hz,
        (end - start - 1) / hz,
        (taken > 0).sum(),
        (taken < 0).sum(),
    )
    if review:
        if (taken < 0).any():
            logger.info("取走未知的 Raw 行 %s，仅能确认目标已提交", _intervals(taken < 0, start))
        _review_geometry(runtime, targets, measured, start)
    return Trajectory(hz, targets, start)


class Replay:
    """回放单个连续段。准备、逐行提交、末行驻留和可选回位共享同一次授权。"""

    def __init__(self, runtime: RealConfig, episode: str | Path, *, segment=None):
        self.runtime = runtime
        self.trajectory = load_trajectory(episode, runtime, segment=segment)
        self.sent_count = 0

    def run(self, termination_requested: Callable[[], bool] | None = None) -> None:
        motion = self.motion = MotionAuthority(termination_requested=termination_requested)
        self.epoch = motion.cancel_epoch
        keyboard = self.keyboard = Keyboard(
            motion, operation_keys=frozenset({"h"}), bindings={"s": motion.request_stop, "q": motion.request_quit}
        )

        def check_services():
            motion.poll_termination()
            keyboard.check_health()

        robot = self.robot = Robot(
            self.runtime.arm, self.runtime.hand, motion=motion, check_services=check_services, strict_hand_crc=True
        )
        try:
            try:
                keyboard.start()
                self.check_input()
                robot.connect()
                self.check_input()
                robot.prepare_streaming(self.epoch, control_hz=self.trajectory.control_hz)
                self.play()
                robot.stop()
                self.wait_for_home()
            except HandOvercurrent:
                robot.check_health()
                logger.warning("XHand 过流，本次回放结束。")
            except OperationCancelled:
                robot.check_health()
                if motion.estop_request or motion.operation_current(self.epoch):
                    raise
                logger.info("Replay stopped by operator")
        except KeyboardInterrupt:
            motion.request_emergency_stop()
            raise
        finally:
            failures = close_runtime(motion, robot, keyboard=keyboard)
            logger.info("回放已提交 %d/%d 行", self.sent_count, len(self.trajectory.targets))
            for stage, error in failures:
                logger.error("%s failed", stage, exc_info=error)
        if failures:
            raise failures[0][1]
        if motion.estop_request:
            raise OperationCancelled("replay emergency stop during shutdown")

    def check_input(self) -> None:
        motion = self.motion
        _, stopped = self.keyboard.poll(timeout=0)
        motion.poll_termination()
        if not motion.operation_current(self.epoch):
            raise OperationCancelled("replay cancelled")
        if stopped:
            self.robot.check_health()
            motion.require_hand_ready()
            raise RobotError("replay device stopped without operator input")

    def wait_for_feedback(self, deadline_ns: int) -> RobotState:
        """等待下一行或末行驻留时持续检查输入和反馈，返回最近一次实测。"""
        while True:
            state = self.robot.read_state()
            self.check_input()
            if issue := state.feedback_issue(self.runtime.arm, self.runtime.hand):
                self.motion.stop_signal.set()
                raise RobotError(f"replay feedback: {issue}")
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return state
            time.sleep(min(0.005, remaining_ns / 1e9))

    def play(self) -> None:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + self.sent_count, event)

        period_ns = self.robot.targets.period_ns
        arm_max_age_ns = int(self.runtime.arm.feedback_max_age_s * 1e9)
        next_ns = 0
        for i, target in enumerate(trajectory.targets):
            command = RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
            current = self.wait_for_feedback(max(next_ns, self.robot.earliest_submission_ns(command)))
            if i == 0:
                trajectory.check_start(current)
            last_row = i == len(trajectory.targets) - 1
            row_deadline_ns = time.monotonic_ns() + (0 if last_row else period_ns)
            # 联合提交不能跨过臂反馈期限；已发布目标的租期仍覆盖下一拍或末行驻留。
            submission = self.robot.send_action(
                command,
                arm_expires_ns=row_deadline_ns + COMMAND_LEASE_NS,
                submit_by_ns=int(current.arm["timestamp_ns"][0]) + arm_max_age_ns,
                initial_state=current,
                on_failure=log_failure,
            )
            self.sent_count += 1
            assert submission is not None and submission.arm_published_ns is not None
            next_ns = submission.arm_published_ns + period_ns
        self.wait_for_feedback(time.monotonic_ns() + ENDPOINT_DWELL_NS)

    def wait_for_home(self) -> None:
        """已经停稳。H 只允许一次回位，S/Q/Esc 仍由键盘回调直接取消。"""
        robot, keyboard, epoch = self.robot, self.keyboard, self.epoch
        motion = self.motion
        keyboard.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while True:
            robot.service_idle()
            motion.require_hand_ready()
            events, _ = keyboard.poll(timeout=0.05)
            if not motion.operation_current(epoch):
                robot.check_health()
                return
            if "h" in events and keyboard.accept_operation() == epoch:
                logger.info("正在回初始位…")
                home_robot(robot, environment=self.runtime.environment, cancel_epoch=epoch)
                logger.info("已回初始位。")
                return
