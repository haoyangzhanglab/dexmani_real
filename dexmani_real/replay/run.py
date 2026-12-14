"""顺序回放 demo，结束后等待操作员回位或退出。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from dexmani_real.replay.trajectory import Trajectory, load_trajectory
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    OperationCancelled,
    RobotCommand,
    RobotError,
)
from dexmani_real.robot.home import home_robot
from dexmani_real.robot.model import ARM_DOF, RobotState
from dexmani_real.robot.system import Robot
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.observation import check_device_feedback
from dexmani_real.runtime.trace import TeleopTiming
from dexmani_real.utils.timing import record_optional_timing

logger = logging.getLogger(__name__)
ENDPOINT_DWELL_NS = 500_000_000

if TYPE_CHECKING:
    from collections.abc import Callable

    from dexmani_real.config.real import RealConfig


@dataclass
class _Playback:
    """单次操作内的回放进度。准备、逐行提交、末行驻留和可选回位共享同一次授权。"""

    robot: Robot
    keyboard: Keyboard
    runtime: RealConfig
    epoch: int
    timing: TeleopTiming | None
    sent_count: int = 0

    def check_input(self) -> None:
        motion = self.robot.motion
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
            if issues := check_device_feedback(state, self.runtime):
                self.robot.motion.stop_signal.set()
                raise RobotError("replay feedback: " + "; ".join(issues))
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return state
            time.sleep(min(0.005, remaining_ns / 1e9))

    def play(self, trajectory: Trajectory) -> None:
        timing = self.timing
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
                        timing, "replay_row", timestamp_ns=submit_now_ns, finished_ns=finished_ns,
                        raw_row=trajectory.raw_start_row + i,
                        arm_published_ns=published_ns, accepted=submission is not None,
                        on_secondary_interrupt=self.robot.motion.request_emergency_stop if submission is None else None,
                    )
            if not last_row:
                current = self.wait_for_feedback(row_deadline_ns)

        # 轨迹入口已拒绝空段，末行完整提交后只驻留一次。
        self.dwell(trajectory, finished_ns)

    def dwell(self, trajectory: Trajectory, started_ns: int) -> None:
        deadline_ns = started_ns + ENDPOINT_DWELL_NS
        dwell_complete = False
        try:
            self.wait_for_feedback(deadline_ns)
            dwell_complete = True
        finally:
            if self.timing is not None:
                # 从 Owner 已记录的反馈中离线读取终点，不增加 SDK 查询。
                record_optional_timing(
                    self.timing, "replay_endpoint", timestamp_ns=started_ns, finished_ns=time.monotonic_ns(),
                    deadline_ns=deadline_ns, raw_row=trajectory.raw_start_row + self.sent_count - 1,
                    qpos=trajectory.targets[-1, :ARM_DOF],
                    on_secondary_interrupt=None if dwell_complete else self.robot.motion.request_emergency_stop,
                )

    def wait_for_home(self) -> None:
        """已经停稳。H 只允许一次回位，S/Q/Esc 仍由键盘回调直接取消。"""
        robot, keyboard, epoch = self.robot, self.keyboard, self.epoch
        motion = robot.motion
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


def run_replay(
    episode_path: str | Path,
    runtime: RealConfig,
    *,
    segment: int | None = None,
    timing_output: str | Path | None = None,
    termination_requested: Callable[[], bool] | None = None,
) -> None:
    """按标称周期提交臂手目标，回放和末行驻留期间持续检查两台设备的反馈。"""
    trajectory = load_trajectory(episode_path, runtime, segment=segment)
    timing = (
        TeleopTiming(
            timing_output, mode="replay", control_hz=trajectory.control_hz,
            arm=runtime.arm, motion=runtime.motion,
        ) if timing_output is not None else None
    )
    motion = MotionAuthority(termination_requested=termination_requested)
    epoch = motion.cancel_epoch
    started = time.monotonic()

    keyboard = Keyboard(
        motion=motion,
        bindings={"s": motion.request_stop, "q": motion.request_quit},
    )

    def check_services():
        motion.poll_termination()
        keyboard.check_health()

    robot = Robot(
        runtime.arm, runtime.hand, motion=motion,
        check_services=check_services, timing=timing, defer_hand_crc=False,
    )
    playback = _Playback(robot, keyboard, runtime, epoch, timing)
    try:
        try:
            keyboard.start()
            playback.check_input()
            robot.connect()
            playback.check_input()
            robot.prepare_streaming(epoch)
            playback.play(trajectory)
            robot.stop()
            if playback.timing is not None:
                # 先保存回放诊断，避免等待按键或 HOME 覆盖环缓冲中的端点反馈。
                trace, playback.timing = playback.timing, None
                if robot.hand is not None:
                    trace.add("xhand_crc", counts=robot.hand.crc_counts)
                trace.write()
            playback.wait_for_home()
        except OperationCancelled:
            robot.check_health()
            if motion.estop_request or motion.operation_current(epoch):
                raise
            logger.info("Replay stopped by operator")
    except KeyboardInterrupt:
        motion.request_emergency_stop()
        raise
    finally:
        failures = close_runtime(motion, robot, keyboard=keyboard, timing=playback.timing)
        logger.info(
            "Replay submitted %d/%d rows; session elapsed %.3f s",
            playback.sent_count, len(trajectory.targets), time.monotonic() - started,
        )
        for stage, error in failures:
            logger.error("%s failed", stage, exc_info=error)
    if failures:
        raise failures[0][1]
    if motion.estop_request:
        raise OperationCancelled("replay emergency stop during shutdown")
