import time
from pathlib import Path
from typing import NamedTuple
import numpy as np
from dexmani_real.actions import encode_actions, solve_action_ee
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import checked_joint_positions, joint_samples
from dexmani_real.experiments.interactive import KeyboardSession, standby_operation
from dexmani_real.geometry.pose import EEF_POSE_DIM
from dexmani_real.kinematics import IKReferenceError, build_ik
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.robot_model import ARM_DOF
from dexmani_real.robots import commands
from dexmani_real.robots.errors import CommandExpired, OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, logger, require

class ReplayTrajectory(NamedTuple):
    period_ns: int
    targets: np.ndarray  # [T, arm + hand]，单位 rad。
    raw_start_row: int
    ee_targets: np.ndarray | None = None  # [T, 9]，基座系 xyz (m) 和 rot6d。

    def solve_ee(self, row, solver, measured, reference, *, control_ns=None):
        assert self.ee_targets is not None
        try:
            return solve_action_ee(
                self.ee_targets[row], solver, measured, reference,
                period_ns=self.period_ns, control_ns=control_ns,
            )
        except (ValueError, IKReferenceError) as exc:
            raise ValueError(f"Raw row {self.raw_start_row + row}: action_ee IK: {exc}") from exc

def load_replay_trajectory(
    episode: str | Path, runtime: RealConfig,
    *, segment=None, rows=None, ee_solver=None,
) -> ReplayTrajectory:
    require(runtime.hand.enabled, "replay requires XHand")

    # 驻留从联合提交返回算起，末行租期还要覆盖提交前的反馈等待。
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

        observed_arm = checked_joint_positions("arm", reader.latest("arm", raw_rows), raw_rows)
        checked_joint_positions("hand", reader.latest("hand", raw_rows), raw_rows)

        if ee_solver is not None:
            # 冻结观测后可能又收到反馈，试算须复用当时 IK 实际看到的那一帧。
            sequence = reader.ticks["control_arm_sequence"][raw_rows]
            ik_feedback = joint_samples(reader.stream("arm"), sequence)["qpos"]

    fk = ee_solver.fk if ee_solver is not None else XArm7Kinematics()
    bounds_m = runtime.environment.eef_bounds_m
    for offset, target in enumerate(targets):
        raw_row = start + offset
        require(
            fk.in_workspace(target[:ARM_DOF], bounds_m),
            f"Raw row {raw_row}: arm target outside workspace",
        )
        require(
            fk.in_workspace(observed_arm[offset], bounds_m),
            f"Raw row {raw_row}: measured arm outside workspace",
        )

    speeds_rad_s = commands.target_speeds(runtime.arm, runtime.hand)
    commands.check_target_steps(
        np.diff(targets, axis=0), speeds_rad_s,
        dt_s=period_ns * 1e-9,
        first_row=start + 1,
    )
    targets.flags.writeable = False

    if ee_solver is None:
        trajectory = ReplayTrajectory(period_ns, targets, start)
    else:
        # 位姿按训练标签解码，手指保留 Raw 的关节精度。
        labels = encode_actions(targets, ["action_ee"], arm_fk=fk)["action_ee"]
        ee_targets = labels[:, :EEF_POSE_DIM].astype(np.float64)
        ee_targets.flags.writeable = False
        trajectory = ReplayTrajectory(period_ns, targets, start, ee_targets)

        # 试算只推进模拟参考，真机从实时反馈重新起步。
        reference = None
        for row, measured in enumerate(ik_feedback):
            require(
                fk.in_workspace(measured, bounds_m),
                f"Raw row {start + row}: IK feedback outside workspace",
            )
            control_ns = (row + 1) * period_ns
            q, step = trajectory.solve_ee(row, ee_solver, measured, reference, control_ns=control_ns)
            reference = step.reference_at(q, control_ns)

    logger.info(
        "回放预检 %s 段 %d [%d, %d) %.2f Hz · %.3f s",
        "action_ee" if ee_solver is not None else "action", segment, start, stop,
        control_hz, (stop - start - 1) / control_hz,
    )
    return trajectory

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

    def __init__(
        self, runtime: RealConfig, episode: str | Path,
        *, segment=None, rows=None, action_key: str = "action",
    ):
        require(action_key in ("action", "action_ee"), f"unsupported replay action: {action_key}")
        self.runtime = runtime
        self.solver = build_ik(runtime) if action_key == "action_ee" else None
        self.trajectory = load_replay_trajectory(
            episode, runtime, segment=segment, rows=rows, ee_solver=self.solver,
        )

    def execute(self) -> None:
        self.check_input()
        self.robot.connect()
        self.check_input()
        self.robot.prepare_streaming(self.epoch, period_ns=self.trajectory.period_ns)

        self.play()
        self.robot.stop()

        keys, epoch = self.keys, self.epoch
        keys.allow_start()
        logger.info(
            "回放结束。H 检查桌面后回位并退出，可能先抬臂，请先清空手中物体。"
            "S/Q 直接退出，Esc 急停。"
        )
        while self.motion.operation_current(epoch):
            self.robot.service_idle()
            self.motion.hand_safety.require_ready()
            if "h" in keys.poll(timeout=0.05) and keys.accept_operation() == epoch:
                return standby_operation(self.robot, epoch)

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

    def _check_start(
        self, command: commands.RobotCommand, state: commands.RobotState,
        recorded_arm: np.ndarray | None,
    ) -> None:
        assert state.hand is not None
        delta_rad = command.joint_delta(state.arm["qpos"], state.hand["qpos"])
        error_rad = np.abs(delta_rad).max()

        # 首拍 IK 会限幅，仅检查限幅后的指令可能漏掉录制起姿偏差。
        if recorded_arm is not None:
            error_rad = max(error_rad, np.abs(recorded_arm - state.arm["qpos"]).max())

        tolerance_deg = self.runtime.replay.max_start_error_deg
        require(error_rad <= np.deg2rad(tolerance_deg), f"start error exceeds {tolerance_deg}°")

    def play(self) -> None:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + row, event)

        period_ns = trajectory.period_ns
        arm_max_age_ns = int(self.runtime.arm.feedback_max_age_s * 1e9)
        start_ns = time.monotonic_ns()
        ik_reference = None
        tracking_limit_rad = self.solver.limits.max_tracking_error if self.solver is not None else None

        try:
            for row, target in enumerate(trajectory.targets):
                # 求解和联合提交共用当拍预算，不能把每帧开销累加到下一拍。
                due_ns = start_ns + row * period_ns
                ik_state = None
                ik_step = None
                arm = target[:ARM_DOF]
                if self.solver is not None:
                    ik_state = self.wait_for_feedback(due_ns)
                    arm, ik_step = trajectory.solve_ee(row, self.solver, ik_state.arm["qpos"], ik_reference)

                command = commands.RobotCommand(arm, target[ARM_DOF:])
                earliest_ns = max(due_ns, self.robot.earliest_submission_ns(command))
                state = self.wait_for_feedback(earliest_ns)
                if ik_state is not None:
                    self.robot.require_feedback(ik_state, stage="replay IK")

                if row == 0:
                    recorded_arm = target[:ARM_DOF] if ik_step is not None else None
                    self._check_start(command, state, recorded_arm)
                    self.motion.hand_safety.warn_since_ns.value = time.monotonic_ns()

                # 新鲜度约束提交时刻，租期还要覆盖下一拍或末行驻留。
                is_last = row == len(trajectory.targets) - 1
                arm_expires_ns = (
                    time.monotonic_ns() + (0 if is_last else period_ns) + commands.COMMAND_LEASE_NS
                )
                submit_by_ns = min(due_ns + period_ns, int(state.arm["timestamp_ns"]) + arm_max_age_ns)

                submission = self.robot.send_action(
                    command,
                    arm_expires_ns=arm_expires_ns,
                    submit_by_ns=submit_by_ns,
                    state=state,
                    origin=ik_state,
                    ik_tracking_limit_rad=tracking_limit_rad,
                    failed=log_failure,
                )
                if submission is None or submission.arm_published_ns is None:
                    raise CommandExpired(f"Raw row {trajectory.raw_start_row + row}: replay submission expired")

                if ik_step is not None:
                    ik_reference = ik_step.commit(submission)
                last_submission = submission

            dwell_until_ns = time.monotonic_ns() + round(self.runtime.replay.endpoint_dwell_s * 1e9)
            self.wait_for_feedback(
                min(dwell_until_ns, last_submission.arm_expires_ns), final=last_submission,
            )
        finally:
            self.motion.hand_safety.warn_since_ns.value = 0
