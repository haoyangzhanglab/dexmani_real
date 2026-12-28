import time
from pathlib import Path
from typing import NamedTuple
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import checked_joint_positions
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots import commands
from dexmani_real.robots.homing import home_robot
from dexmani_real.ui.keyboard import KeyboardSession
from dexmani_real.utils import SERVICE_POLL_S, logger, require

class ReplayTrajectory(NamedTuple):
    period_ns: int
    targets: np.ndarray  # 每行一次完整提交，臂关节在前，手关节在后。
    raw_start_row: int

    def joint_error_rad(self, row: int, state: commands.RobotState) -> np.ndarray:
        assert state.hand is not None
        measured = np.concatenate((state.arm["qpos"], state.hand["qpos"]))
        return np.abs(measured - self.targets[row])

    def check_start(self, state: commands.RobotState, tolerance_deg: float) -> None:
        require(
            self.joint_error_rad(0, state).max() <= np.deg2rad(tolerance_deg),
            f"start error exceeds {tolerance_deg}°",
        )

def load_replay_trajectory(episode: str | Path, runtime: RealConfig, *, segment=None, rows=None) -> ReplayTrajectory:
    require(runtime.hand.enabled, "replay requires XHand")
    # 驻留从联合提交返回算起，末行臂目标的租期还须覆盖提交时的反馈预算。
    require(
        runtime.replay.endpoint_dwell_s + runtime.arm.feedback_max_age_s < commands.COMMAND_LEASE_NS * 1e-9,
        "short replay lease",
    )

    with RawEpisodeReader(episode) as reader:
        if issue := reader.replay_issue:
            raise ValueError(f"{reader.path}: {issue}")
        hz, period_ns = reader.control_hz, runtime.control_period_ns(reader.control_hz)
        segment, start, end = _select_replay_range(reader.replay_ranges, segment, rows)
        targets = reader.checked_targets(
            range(start, end),
            (runtime.arm.joint_limit_lower, runtime.arm.joint_limit_upper),
            (runtime.hand.qpos_min_rad, runtime.hand.qpos_max_rad),
        )

        def measured(name):
            return checked_joint_positions(name, reader.latest(name, slice(start, end)), lambda i: start + i)

        measured_arm = measured("arm")
        measured("hand")

    fk, bounds = XArm7Kinematics(), runtime.environment.eef_bounds_m
    for row, target in enumerate(targets):
        require(fk.in_workspace(target[:ARM_DOF], bounds), f"Raw row {start + row}: arm target outside workspace")
        require(fk.in_workspace(measured_arm[row], bounds), f"Raw row {start + row}: measured arm outside workspace")

    speeds = commands.target_speeds(runtime.arm, runtime.hand)
    commands.check_target_steps(np.diff(targets, axis=0), speeds, dt_s=period_ns * 1e-9, first_row=start + 1)
    targets.flags.writeable = False
    logger.info("回放预检 段 %d [%d, %d) %.2f Hz · %.3f s", segment, start, end, hz, (end - start - 1) / hz)
    return ReplayTrajectory(period_ns, targets, start)

def _select_replay_range(segments, segment, rows):
    if rows is not None:
        require(segment is None, "choose --segment or --rows")
        start, end = rows
        for index, (first, stop) in enumerate(segments):
            if first <= start < end <= stop:
                return index, start, end
        raise ValueError(f"replay cannot cross gaps: {segments}")
    segment = 0 if segment is None and len(segments) == 1 else segment
    require(segment is not None and 0 <= segment < len(segments), f"select one interval: {segments}")
    return segment, *segments[segment]

class ReplaySession(KeyboardSession):
    operation_keys, stop_key = frozenset("h"), True

    def __init__(self, runtime: RealConfig, episode: str | Path, *, segment=None, rows=None):
        self.runtime = runtime
        self.trajectory = load_replay_trajectory(episode, runtime, segment=segment, rows=rows)

    def execute(self):
        self.check_input()
        self.robot.connect()
        self.check_input()
        self.robot.prepare_streaming(self.epoch, period_ns=self.trajectory.period_ns)

        final_state = self.play()
        self.robot.stop()
        error_deg = np.rad2deg(self.trajectory.joint_error_rad(-1, final_state))
        logger.info(
            "停止前最近反馈与末行目标的最大关节偏差，臂 %.2f°，手 %.2f°",
            error_deg[:ARM_DOF].max(), error_deg[ARM_DOF:].max(),
        )

        keys, epoch = self.keys, self.epoch
        keys.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while self.motion.operation_current(epoch):
            self.robot.service_idle()
            self.motion.hand_safety.require_ready()
            if "h" in keys.poll(timeout=0.05) and keys.accept_operation() == epoch:
                return home_robot(self.robot, cancel_epoch=epoch)

    def check_input(self):
        self.keys.poll()
        self.motion.poll_termination()
        require(self.motion.operation_current(self.epoch), "replay cancelled", commands.OperationCancelled)
        self.robot.check_motion_allowed()

    def wait_for_feedback(self, until_ns: int, *, final: commands.CommandSubmission | None = None) -> commands.RobotState:
        """驻留是最短等待时间。末行没有后继提交替它核对首次伺服回执。"""
        while True:
            state = self.robot.read_state()
            self.check_input()
            self.robot.require_feedback(state, stage="replay")

            remaining_ns = until_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                if final is None:
                    return state

                accepted = self.robot.arm_servo_accepted(final.command_id)
                remaining_ns = final.arm_expires_ns - time.monotonic_ns()
                if remaining_ns <= 0:
                    raise commands.CommandExpired(f"replay final arm command {final.command_id} unconfirmed within lease")
                if accepted:
                    return state
            time.sleep(min(SERVICE_POLL_S, remaining_ns / 1e9))

    def play(self) -> commands.RobotState:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + row, event)

        period_ns, arm_max_age_ns = trajectory.period_ns, int(self.runtime.arm.feedback_max_age_s * 1e9)
        next_step_ns = 0
        for row, target in enumerate(trajectory.targets):
            command = commands.RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
            state = self.wait_for_feedback(max(next_step_ns, self.robot.earliest_submission_ns(command)))
            if row == 0:
                trajectory.check_start(state, self.runtime.replay.max_start_error_deg)

            # 反馈新鲜度限制本次提交，臂目标的租期还要覆盖下一拍或末行驻留。
            last_row = row == len(trajectory.targets) - 1
            arm_expires_ns = (time.monotonic_ns() + (0 if last_row else period_ns)) + commands.COMMAND_LEASE_NS
            submit_by_ns = int(state.arm["timestamp_ns"]) + arm_max_age_ns
            submission = self.robot.send_action(command, arm_expires_ns, submit_by_ns, state=state, failed=log_failure)
            assert submission is not None and submission.arm_published_ns is not None
            next_step_ns = submission.arm_published_ns + period_ns

        dwell_until_ns = time.monotonic_ns() + round(self.runtime.replay.endpoint_dwell_s * 1e9)
        return self.wait_for_feedback(min(dwell_until_ns, submission.arm_expires_ns), final=submission)
