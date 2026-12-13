"""顺序回放 demo，结束后等待操作员回位或退出。"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from dexmani_real.replay.trajectory import load_trajectory
from dexmani_real.robot.authority import MotionAuthority
from dexmani_real.robot.commands import (
    COMMAND_LEASE_NS,
    OperationCancelled,
    RobotCommand,
    RobotError,
)
from dexmani_real.robot.home import home_robot
from dexmani_real.robot.model import ARM_DOF
from dexmani_real.robot.system import Robot, RobotState
from dexmani_real.runtime.keyboard import Keyboard
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.observation import check_device_feedback
from dexmani_real.runtime.trace import TeleopTiming
from dexmani_real.utils.timing import record_optional_timing

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dexmani_real.config.real import RealConfig


def run_replay(
    episode_path: str | Path,
    runtime: RealConfig,
    *,
    segment: int | None = None,
    timing_output: str | Path | None = None,
) -> None:
    """按标称周期提交臂手目标，回放和末行驻留期间持续检查两台设备的反馈。"""
    trajectory = load_trajectory(episode_path, runtime, segment=segment)
    period_ns = round(1e9 / trajectory.control_hz)
    timing = (
        TeleopTiming(
            timing_output, mode="replay", control_hz=trajectory.control_hz,
            arm=runtime.arm, motion=runtime.motion,
        ) if timing_output is not None else None
    )
    motion = MotionAuthority()
    epoch = motion.cancel_epoch
    robot = keyboard = None
    sent_count = 0
    started = time.monotonic()

    try:
        keyboard = Keyboard(
            motion=motion,
            bindings={"s": motion.request_stop, "q": motion.request_quit},
        )
        robot = Robot(
            runtime.arm, runtime.hand, motion=motion,
            check_services=keyboard.check_health, timing=timing, defer_hand_crc=False,
        )

        def check_input(*, waiting_for_home=False) -> list[str]:
            robot.check_health()
            events, stopped = keyboard.poll(timeout=0.05 if waiting_for_home else 0)
            if not motion.operation_current(epoch):
                raise OperationCancelled("replay cancelled")
            if stopped and not waiting_for_home:
                raise RobotError("replay device stopped without operator input")
            return events

        def read_feedback() -> RobotState:
            state = robot.read_state()
            check_input()
            if issues := check_device_feedback(state, runtime):
                motion.stop_signal.set()
                raise RobotError("replay feedback: " + "; ".join(issues))
            return state

        def wait_until(deadline_ns: int) -> RobotState:
            while True:
                state = read_feedback()
                remaining_ns = deadline_ns - time.monotonic_ns()
                if remaining_ns <= 0:
                    return state
                time.sleep(min(0.005, remaining_ns / 1e9))

        keyboard.start()
        check_input()
        robot.connect()
        check_input()
        robot.prepare_streaming(epoch)
        current = read_feedback()
        initial = np.concatenate((current.arm["qpos"][0], cast(np.ndarray, current.hand)["qpos"][0]))
        if np.any(np.abs(initial - trajectory.targets[0]) > np.deg2rad(10)):
            raise ValueError(
                "start differs by more than 10 degrees; position the robot before replay"
            )
        arm_max_age_ns = int(runtime.arm.feedback_max_age_s * 1e9)
        for i, target in enumerate(trajectory.targets):
            last_row = i == len(trajectory.targets) - 1
            submit_now_ns = time.monotonic_ns()
            row_deadline_ns = submit_now_ns if last_row else submit_now_ns + period_ns
            submission = None
            failure: dict = {}
            command = RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
            try:
                # 联合提交不能跨过臂反馈期限；已发布目标的租期仍覆盖下一拍或末行驻留。
                lease_end = row_deadline_ns + COMMAND_LEASE_NS
                submission = robot.send_action(
                    command,
                    expires_ns=min(lease_end, int(current.arm["timestamp_ns"][0]) + arm_max_age_ns),
                    arm_expires_ns=lease_end,
                    on_failure=failure.update if timing is not None else None,
                )
                sent_count += 1
                dwell_started_ns = time.monotonic_ns() if last_row else 0
            finally:
                if timing is not None:
                    record_optional_timing(
                        timing, "replay_row", timestamp_ns=submit_now_ns, finished_ns=time.monotonic_ns(),
                        raw_row=trajectory.raw_start_row + i,
                        arm_published_ns=submission.arm_published_ns if submission is not None else failure.get("arm_published_ns"),
                        accepted=submission is not None,
                        on_secondary_interrupt=motion.request_emergency_stop if submission is None else None,
                    )
            if not last_row:
                current = wait_until(row_deadline_ns)
                continue
            dwell_deadline_ns = dwell_started_ns + 500_000_000
            dwell_complete = False
            try:
                wait_until(dwell_deadline_ns)
                dwell_complete = True
            finally:
                if timing is not None:
                    # 从 Owner 已记录的反馈中离线读取终点，不增加 SDK 查询。
                    record_optional_timing(
                        timing, "replay_endpoint", timestamp_ns=dwell_started_ns, finished_ns=time.monotonic_ns(),
                        deadline_ns=dwell_deadline_ns, raw_row=trajectory.raw_start_row + i, qpos=command.arm_qpos,
                        on_secondary_interrupt=None if dwell_complete else motion.request_emergency_stop,
                    )
        robot.stop()
        if timing is not None:
            # 先保存回放诊断，避免等待按键或 HOME 覆盖环缓冲中的端点反馈。
            playback_timing, timing = timing, None
            if robot.hand is not None:
                playback_timing.add("xhand_crc", counts=robot.hand.crc_counts)
            playback_timing.write()
        keyboard.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while True:
            robot.service_idle()
            events = check_input(waiting_for_home=True)
            if "h" in events and keyboard.accept_operation() == epoch:
                break

        logger.info("正在回初始位…")
        home_robot(robot, environment=runtime.environment, cancel_epoch=epoch)
        logger.info("已回初始位。")
    except OperationCancelled:
        if robot is not None:
            robot.check_health()
        if motion.estop_request or motion.operation_current(epoch):
            raise
        logger.info("Replay stopped by operator")
    finally:
        primary = sys.exc_info()[1]
        if isinstance(primary, KeyboardInterrupt):
            motion.request_emergency_stop()
        failures = close_runtime(motion, robot, keyboard=keyboard)
        with motion.cleanup_stage(failures, "timing_output"):
            if timing is not None:
                timing.write()
        logger.info(
            "Replay submitted %d/%d rows; session elapsed %.3f s",
            sent_count, len(trajectory.targets), time.monotonic() - started,
        )
        for stage, error in failures[1:] if primary is None else failures:
            logger.error("%s failed", stage, exc_info=(type(error), error, error.__traceback__))
        if primary is None and failures:
            raise failures[0][1]
    if motion.estop_request:
        raise OperationCancelled("replay emergency stop during shutdown")
