import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.real import RealConfig, ReplayConfig
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import interruption_reason
from dexmani_real.kinematics.robot_model import ARM_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.robots import commands
from dexmani_real.robots.commands import RobotState
from dexmani_real.robots.homing import home_robot
from dexmani_real.ui.keyboard import KeyboardSession
from dexmani_real.utils import SERVICE_POLL_S, logger, require


@dataclass
class ReplayTrajectory:
    period_ns: int
    targets: np.ndarray  # 每行一次完整提交，臂关节在前，手关节在后。
    measured: np.ndarray
    raw_start_row: int
    settings: ReplayConfig

    def check_start(self, state: RobotState) -> None:
        assert state.hand is not None
        initial = np.concatenate((state.arm["qpos"][0], state.hand["qpos"][0]))
        # 要求每个关节都能确认在范围内，NaN 不能作为允许起动的证据。
        tolerance = self.settings.max_start_error_deg
        require(np.all(np.abs(initial - self.targets[0]) <= np.deg2rad(tolerance)), f"start error exceeds {tolerance}°")


def load_replay_trajectory(episode_path, runtime, *, segment=None, rows=None):
    require(runtime.hand.enabled, "replay requires XHand")
    # 驻留从联合提交返回算起。末行的设备租期还必须覆盖本次提交的反馈预算。
    if runtime.replay.endpoint_dwell_s + runtime.arm.feedback_max_age_s >= commands.COMMAND_LEASE_NS * 1e-9:
        raise ValueError("replay.endpoint_dwell_s plus arm.feedback_max_age_s must fit the command lease")
    with RawEpisodeReader(episode_path) as reader:
        if issue := interruption_reason(reader.source_metadata()):
            raise ValueError(f"{reader.path}: {issue}")
        hz = reader.control_hz
        period_ns = runtime.control_period_ns(hz)
        require(reader.hand_enabled, "replay requires recorded XHand targets")
        segment, start, end = _select_replay_range(reader.replay_ranges, segment, rows)
        targets = reader.targets[start:end]
        measured = np.column_stack([reader.latest(name, slice(start, end), field="qpos") for name in ("arm", "hand")])
        require(np.isfinite(measured).all(), "nonfinite measured joints in replay segment")
    lower = np.r_[runtime.arm.joint_limit_lower, runtime.hand.qpos_min_rad]
    upper = np.r_[runtime.arm.joint_limit_upper, runtime.hand.qpos_max_rad]
    valid = (lower <= targets) & (targets <= upper)
    if not valid.all():
        row, joint = np.argwhere(~valid)[0]
        name = (*XARM7_JOINT_NAMES, *XHAND_SDK_JOINT_NAMES)[joint]
        raise ValueError(f"Raw row {start + row}: {name} outside limits")
    speeds = commands.target_speeds(runtime.arm, runtime.hand)
    commands.check_target_steps(np.diff(targets, axis=0), speeds, dt_s=period_ns * 1e-9, first_row=start + 1)
    logger.info("回放预检 段 %d [%d, %d) %.2f Hz · %.3f s", segment, start, end, hz, (end - start - 1) / hz)
    return ReplayTrajectory(period_ns, targets, measured, start, runtime.replay)


def _select_replay_range(segments, segment, rows):
    if rows is not None:
        require(segment is None, "choose --segment or --rows")
        start, end = rows
        for index, (a, b) in enumerate(segments):
            if a <= start < end <= b:
                return index, start, end
        raise ValueError(f"replay cannot cross gaps: {segments}")
    if segment is None and len(segments) == 1:
        segment = 0
    require(segment is not None and 0 <= segment < len(segments), f"select one interval: {segments}")
    return segment, *segments[segment]


class ReplaySession(KeyboardSession):
    operation_keys = frozenset("h")
    stop_key = True

    def __init__(self, runtime: RealConfig, episode, *, segment=None, rows=None):
        self.runtime = runtime
        self.trajectory = load_replay_trajectory(episode, runtime, segment=segment, rows=rows)

    def execute(self):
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

    def check_input(self):
        self.keys.poll(timeout=0)
        self.motion.poll_termination()
        require(self.motion.operation_current(self.epoch), "replay cancelled", commands.OperationCancelled)
        self.robot.check_motion_allowed()

    def wait_for_feedback(self, deadline_ns: int) -> RobotState:
        while True:
            state = self.robot.read_state()
            self.check_input()
            state.require_feedback(self.runtime.arm, self.runtime.hand, stage="replay")
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return state
            time.sleep(min(SERVICE_POLL_S, remaining_ns / 1e9))

    def play(self) -> None:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + i, event)

        period_ns = self.robot.targets.period_ns
        arm_max_age_ns = int(self.runtime.arm.feedback_max_age_s * 1e9)
        next_ns = 0
        for i, target in enumerate(trajectory.targets):
            command = commands.RobotCommand(target[:ARM_DOF], target[ARM_DOF:])
            current = self.wait_for_feedback(max(next_ns, self.robot.earliest_submission_ns(command)))
            if i == 0:
                trajectory.check_start(current)
            last_row = i == len(trajectory.targets) - 1
            row_deadline_ns = time.monotonic_ns() + (0 if last_row else period_ns)
            # 联合提交不能跨过臂反馈期限；已发布目标的租期仍覆盖下一拍或末行驻留。
            expires = row_deadline_ns + commands.COMMAND_LEASE_NS
            submit_by = int(current.arm["timestamp_ns"][0]) + arm_max_age_ns
            submission = self.robot.send_action(command, expires, submit_by, state=current, failed=log_failure)
            assert submission is not None and submission.arm_published_ns is not None
            next_ns = submission.arm_published_ns + period_ns
        self.wait_for_feedback(time.monotonic_ns() + round(trajectory.settings.endpoint_dwell_s * 1e9))
