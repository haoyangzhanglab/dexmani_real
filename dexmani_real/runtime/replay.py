"""回放一段连续的 Raw 臂手目标，结束后等待操作员回位或退出。"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.config.real import RealConfig
from dexmani_real.control.homing import home_robot
from dexmani_real.data.reader import RawReader
from dexmani_real.geometry.robot_model import ARM_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import COMMAND_LEASE_NS, OperationCancelled, RobotCommand, RobotError
from dexmani_real.robot.state import RobotState
from dexmani_real.robot.system import Robot
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.trace import ControlTrace
from dexmani_real.utils.timing import record_optional_timing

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


def load_trajectory(episode_path: str | Path, runtime: RealConfig, *, segment: int | None = None) -> Trajectory:
    """读取整段已提交目标，在连接设备前核对操作限位。"""
    if not runtime.hand.enabled:
        raise ValueError("replay requires XHand")
    with RawReader(episode_path) as reader:
        hz = reader.control_hz
        runtime.validate_robot(hand_target_hz=hz)
        timing = reader.read_timing()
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
    missing = np.flatnonzero(~submitted)
    if missing.size:
        raise ValueError(f"replay requires a submitted target at row {start + missing[0]}")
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
    return Trajectory(hz, targets, start)


class Replay:
    """回放单个连续段。准备、逐行提交、末行驻留和可选回位共享同一次授权。"""

    def __init__(self, runtime: RealConfig, episode: str | Path, *, segment=None, timing_output=None):
        self.runtime = runtime
        self.trajectory = load_trajectory(episode, runtime, segment=segment)
        self.sent_count = 0
        self.timing = None
        if timing_output is not None:
            self.timing = ControlTrace(
                timing_output,
                mode="replay",
                control_hz=self.trajectory.control_hz,
                arm=runtime.arm,
                motion=runtime.motion,
            )

    def run(self, termination_requested: Callable[[], bool] | None = None) -> None:
        motion = self.motion = MotionAuthority(termination_requested=termination_requested)
        self.epoch = motion.cancel_epoch
        started = time.monotonic()
        keyboard = self.keyboard = Keyboard(
            motion=motion, bindings={"s": motion.request_stop, "q": motion.request_quit}
        )

        def check_services():
            motion.poll_termination()
            keyboard.check_health()

        robot = self.robot = Robot(
            self.runtime.arm,
            self.runtime.hand,
            motion=motion,
            check_services=check_services,
            timing=self.timing,
            defer_hand_crc=False,
        )
        try:
            try:
                keyboard.start()
                self.check_input()
                robot.connect()
                self.check_input()
                robot.prepare_streaming(self.epoch)
                self.play()
                robot.stop()
                if self.timing is not None:
                    # 在等待按键或回位前保存诊断，保留末行驻留期间的反馈。
                    trace, self.timing = self.timing, None
                    if robot.hand is not None:
                        trace.add("xhand_crc", counts=robot.hand.crc_counts)
                    trace.write()
                self.wait_for_home()
            except OperationCancelled:
                robot.check_health()
                if motion.estop_request or motion.operation_current(self.epoch):
                    raise
                logger.info("Replay stopped by operator")
        except KeyboardInterrupt:
            motion.request_emergency_stop()
            raise
        finally:
            failures = close_runtime(motion, robot, keyboard=keyboard, timing=self.timing)
            logger.info(
                "Replay submitted %d/%d rows; session elapsed %.3f s",
                self.sent_count,
                len(self.trajectory.targets),
                time.monotonic() - started,
            )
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
            raise RobotError("replay device stopped without operator input")

    def wait_for_feedback(self, deadline_ns: int = 0) -> RobotState:
        """等待下一行或末行驻留时持续检查输入和反馈，返回最近一次实测。"""
        while True:
            state = self.robot.read_state()
            self.check_input()
            if issues := state.feedback_issues(self.runtime.arm, self.runtime.hand):
                self.motion.stop_signal.set()
                raise RobotError("replay feedback: " + "; ".join(issues))
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return state
            time.sleep(min(0.005, remaining_ns / 1e9))

    def play(self) -> None:
        trajectory, timing = self.trajectory, self.timing
        period_ns = round(1e9 / trajectory.control_hz)
        current = self.wait_for_feedback()
        trajectory.check_start(current)
        arm_max_age_ns = int(self.runtime.arm.feedback_max_age_s * 1e9)
        for i, target in enumerate(trajectory.targets):
            last_row = i == len(trajectory.targets) - 1
            submit_now_ns = time.monotonic_ns()
            row_deadline_ns = submit_now_ns if last_row else submit_now_ns + period_ns
            submission = None
            failure: dict | None = {} if timing is not None else None
            command = RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
            try:
                # 联合提交不能跨过臂反馈期限；已发布目标的租期仍覆盖下一拍或末行驻留。
                lease_end = row_deadline_ns + COMMAND_LEASE_NS
                submission = self.robot.send_action(
                    command,
                    expires_ns=min(lease_end, int(current.arm["timestamp_ns"][0]) + arm_max_age_ns),
                    arm_expires_ns=lease_end,
                    on_failure=failure.update if failure is not None else None,
                )
                self.sent_count += 1
            finally:
                finished_ns = time.monotonic_ns()
                if failure is not None:
                    published_ns = submission.arm_published_ns if submission else failure.get("arm_published_ns")
                    record_optional_timing(
                        timing,
                        "replay_row",
                        timestamp_ns=submit_now_ns,
                        finished_ns=finished_ns,
                        raw_row=trajectory.raw_start_row + i,
                        arm_published_ns=published_ns,
                        accepted=submission is not None,
                        on_secondary_interrupt=self.motion.request_emergency_stop if submission is None else None,
                    )
            if not last_row:
                current = self.wait_for_feedback(row_deadline_ns)

        # 轨迹入口已拒绝空段，末行完整提交后只驻留一次。
        self.dwell(finished_ns)

    def dwell(self, started_ns: int) -> None:
        trajectory = self.trajectory
        deadline_ns = started_ns + ENDPOINT_DWELL_NS
        dwell_complete = False
        try:
            self.wait_for_feedback(deadline_ns)
            dwell_complete = True
        finally:
            if self.timing is not None:
                # 从 Owner 已记录的反馈中离线读取终点，不增加 SDK 查询。
                record_optional_timing(
                    self.timing,
                    "replay_endpoint",
                    timestamp_ns=started_ns,
                    finished_ns=time.monotonic_ns(),
                    deadline_ns=deadline_ns,
                    raw_row=trajectory.raw_start_row + self.sent_count - 1,
                    qpos=trajectory.targets[-1, :ARM_DOF],
                    on_secondary_interrupt=None if dwell_complete else self.motion.request_emergency_stop,
                )

    def wait_for_home(self) -> None:
        """已经停稳。H 只允许一次回位，S/Q/Esc 仍由键盘回调直接取消。"""
        robot, keyboard, epoch = self.robot, self.keyboard, self.epoch
        motion = self.motion
        keyboard.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while True:
            robot.service_idle()
            events, _ = keyboard.poll(timeout=0.05)
            if not motion.operation_current(epoch):
                robot.check_health()
                return
            if "h" in events and keyboard.accept_operation() == epoch:
                logger.info("正在回初始位…")
                home_robot(robot, environment=self.runtime.environment, cancel_epoch=epoch)
                logger.info("已回初始位。")
                return
