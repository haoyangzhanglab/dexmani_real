import time
from pathlib import Path
from typing import NamedTuple
import numpy as np
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import checked_joint_positions
from dexmani_real.experiments.interactive import KeyboardSession
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots import commands
from dexmani_real.robots.errors import CommandExpired, OperationCancelled
from dexmani_real.robots.homing import home_robot
from dexmani_real.utils import SERVICE_POLL_S, logger, require

class ReplayTrajectory(NamedTuple):
    period_ns: int
    targets: np.ndarray  # [T, arm + hand]，单位 rad。
    raw_start_row: int

def load_replay_trajectory(
    episode: str | Path, runtime: RealConfig,
    *, segment=None, rows=None,
) -> ReplayTrajectory:
    require(runtime.hand.enabled, "replay requires XHand")

    # 驻留从联合提交返回算起，末行臂目标的租期还须覆盖提交时的反馈预算。
    require(
        runtime.replay.endpoint_dwell_s + runtime.arm.feedback_max_age_s < commands.COMMAND_LEASE_NS * 1e-9,
        "short replay lease",
    )

    with RawEpisodeReader(episode) as reader:
        if issue := reader.interruption_reason:
            raise ValueError(f"{reader.path}: {issue}")
        if count := len(reader.stream("overcurrent")):
            logger.warning("本轮 Raw 记录了 %d 次 XHand 过流告警，请检查回放片段", count)

        control_hz = reader.control_hz
        period_ns = runtime.control_period_ns(control_hz)
        segment, start, stop = _select_replay_range(reader.replay_ranges, segment, rows)
        raw_rows = np.arange(start, stop)
        targets = reader.checked_targets(
            raw_rows,
            (runtime.arm.joint_limit_lower, runtime.arm.joint_limit_upper),
            (runtime.hand.qpos_min_rad, runtime.hand.qpos_max_rad),
        )

        measured_arm = checked_joint_positions("arm", reader.latest("arm", raw_rows), raw_rows)
        checked_joint_positions("hand", reader.latest("hand", raw_rows), raw_rows)

    fk = XArm7Kinematics()
    bounds_m = runtime.environment.eef_bounds_m
    for offset, target in enumerate(targets):
        raw_row = start + offset
        require(
            fk.in_workspace(target[:ARM_DOF], bounds_m),
            f"Raw row {raw_row}: arm target outside workspace",
        )
        require(
            fk.in_workspace(measured_arm[offset], bounds_m),
            f"Raw row {raw_row}: measured arm outside workspace",
        )

    speeds_rad_s = commands.target_speeds(runtime.arm, runtime.hand)
    commands.check_target_steps(
        np.diff(targets, axis=0), speeds_rad_s,
        dt_s=period_ns * 1e-9,
        first_row=start + 1,
    )
    targets.flags.writeable = False
    logger.info(
        "回放预检 段 %d [%d, %d) %.2f Hz · %.3f s",
        segment, start, stop,
        control_hz, (stop - start - 1) / control_hz,
    )
    return ReplayTrajectory(period_ns, targets, start)

def _select_replay_range(segments, segment, rows) -> tuple[int, int, int]:
    if rows is not None:
        require(segment is None, "choose --segment or --rows")
        start, stop = rows
        for index, (segment_start, segment_stop) in enumerate(segments):
            if segment_start <= start < stop <= segment_stop:
                return index, start, stop
        raise ValueError(f"replay cannot cross gaps: {segments}")

    if segment is None and len(segments) == 1:
        segment = 0
    require(segment is not None and 0 <= segment < len(segments), f"select one interval: {segments}")
    return segment, *segments[segment]

class ReplaySession(KeyboardSession):
    operation_keys = frozenset("h")
    stop_key = True

    def __init__(self, runtime: RealConfig, episode: str | Path, *, segment=None, rows=None):
        self.runtime = runtime
        self.trajectory = load_replay_trajectory(episode, runtime, segment=segment, rows=rows)

    def execute(self) -> None:
        self.check_input()
        self.robot.connect()
        self.check_input()
        self.robot.prepare_streaming(self.epoch, period_ns=self.trajectory.period_ns)

        self.play()
        self.robot.stop()

        keys, epoch = self.keys, self.epoch
        keys.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while self.motion.operation_current(epoch):
            self.robot.service_idle()
            self.motion.hand_safety.require_ready()
            if "h" in keys.poll(timeout=0.05) and keys.accept_operation() == epoch:
                return home_robot(self.robot, cancel_epoch=epoch)

    def check_input(self) -> None:
        self.keys.poll()
        self.motion.poll_termination()
        require(self.motion.operation_current(self.epoch), "replay cancelled", OperationCancelled)
        self.robot.check_motion_allowed()

    def wait_for_feedback(
        self, until_ns: int,
        *, final: commands.CommandSubmission | None = None,
    ) -> commands.RobotState:
        """末行没有后续提交来核对首次伺服回执，驻留结束仍须确认。"""
        while True:
            state = self.robot.read_state()
            self.check_input()
            self.robot.require_feedback(state, stage="replay")

            remaining_ns = until_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                if final is None:
                    return state

                # 驻留结束后只等末行回执，等待上限是这条指令的到期时刻。
                accepted = self.robot.arm_servo_accepted(final.command_id)
                remaining_ns = final.arm_expires_ns - time.monotonic_ns()
                if remaining_ns <= 0:
                    raise CommandExpired(
                        f"replay final arm command {final.command_id} unconfirmed within lease"
                    )
                if accepted:
                    return state

            time.sleep(min(SERVICE_POLL_S, remaining_ns / 1e9))

    def play(self) -> None:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + row, event)

        period_ns = trajectory.period_ns
        arm_max_age_ns = int(self.runtime.arm.feedback_max_age_s * 1e9)
        next_step_ns = 0

        try:
            for row, target in enumerate(trajectory.targets):
                command = commands.RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
                earliest_ns = max(next_step_ns, self.robot.earliest_submission_ns(command))
                state = self.wait_for_feedback(earliest_ns)

                if row == 0:
                    assert state.hand is not None
                    delta_rad = command.joint_delta(state.arm["qpos"], state.hand["qpos"])
                    tolerance_deg = self.runtime.replay.max_start_error_deg
                    require(
                        np.abs(delta_rad).max() <= np.deg2rad(tolerance_deg),
                        f"start error exceeds {tolerance_deg}°",
                    )
                    self.motion.hand_safety.warn_since_ns.value = time.monotonic_ns()

                # 反馈新鲜度限制本次提交，臂目标的租期还要覆盖下一拍或末行驻留。
                is_last = row == len(trajectory.targets) - 1
                arm_expires_ns = time.monotonic_ns() + (0 if is_last else period_ns) + commands.COMMAND_LEASE_NS
                submit_by_ns = int(state.arm["timestamp_ns"]) + arm_max_age_ns

                submission = self.robot.send_action(
                    command,
                    arm_expires_ns=arm_expires_ns,
                    submit_by_ns=submit_by_ns,
                    state=state,
                    failed=log_failure,
                )
                assert submission is not None and submission.arm_published_ns is not None
                next_step_ns = submission.arm_published_ns + period_ns

            dwell_until_ns = time.monotonic_ns() + round(self.runtime.replay.endpoint_dwell_s * 1e9)
            self.wait_for_feedback(min(dwell_until_ns, submission.arm_expires_ns), final=submission)
        finally:
            self.motion.hand_safety.warn_since_ns.value = 0
