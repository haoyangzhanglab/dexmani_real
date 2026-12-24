"""回放一段连续的 Raw 臂手目标，结束后等待操作员回位或退出。"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_real.configs.deploy import ReplayConfig
from dexmani_real.configs.real import RealConfig
from dexmani_real.datasets.raw.actions import row_ranges
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import interruption_reason
from dexmani_real.kinematics.forward import XArm7Kinematics
from dexmani_real.kinematics.robot_model import ARM_DOF, XARM7_JOINT_NAMES, XHAND_SDK_JOINT_NAMES
from dexmani_real.robots import commands
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.homing import home_robot
from dexmani_real.robots.state import RobotState
from dexmani_real.robots.xarm7_xhand import XArm7XHand
from dexmani_real.ui.cli import close_runtime
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils.timing import SERVICE_POLL_S, sampling_period_ns

logger = logging.getLogger(__name__)


@dataclass
class ReplayTrajectory:
    control_hz: float
    targets: np.ndarray  # 每行一次完整提交，臂关节在前，手关节在后。
    raw_start_row: int
    settings: ReplayConfig

    def check_start(self, state: RobotState) -> None:
        """回放入口已要求启用 XHand，执行前对照两台设备的新鲜实测状态。"""
        assert state.hand is not None
        initial = np.concatenate((state.arm["qpos"][0], state.hand["qpos"][0]))
        # 要求每个关节都能确认在范围内，NaN 不能作为允许起动的证据。
        tolerance = self.settings.max_start_error_deg
        if not np.all(np.abs(initial - self.targets[0]) <= np.deg2rad(tolerance)):
            raise ValueError(f"replay requires every measured joint within {tolerance:g} degrees of the start")


def load_replay_trajectory(
    episode_path: str | Path,
    runtime: RealConfig,
    *,
    segment: int | None = None,
    rows: Sequence[int] | None = None,
    review: bool = False,
) -> ReplayTrajectory:
    """读取整段已提交目标，在连接设备前核对操作限位。"""
    if not runtime.hand.enabled:
        raise ValueError("replay requires XHand")
    # 驻留从联合提交返回算起。末行的设备租期还必须覆盖本次提交的反馈预算。
    if runtime.replay.endpoint_dwell_s + runtime.arm.feedback_max_age_s >= commands.COMMAND_LEASE_NS * 1e-9:
        raise ValueError("replay.endpoint_dwell_s plus arm.feedback_max_age_s must fit the command lease")
    with RawEpisodeReader(episode_path) as reader:
        source = reader.source_metadata()
        if issue := interruption_reason(source):
            raise ValueError(f"{reader.path}: {issue}")
        hz = reader.control_hz
        runtime.validate_robot(hand_target_hz=hz)
        if not reader.hand_enabled:
            raise ValueError("replay requires recorded XHand targets")
        segment, start, end = _select_replay_range(reader.replay_ranges, segment, rows)
        targets = reader.targets[start:end]
        measured = np.column_stack([reader.latest(name, slice(start, end), field="qpos") for name in ("arm", "hand")])
        if not np.isfinite(measured).all():
            raise ValueError("nonfinite measured joints in replay segment")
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
    commands.check_target_steps(
        np.diff(targets, axis=0),
        commands.target_speeds(runtime.arm, runtime.hand),
        dt_s=sampling_period_ns(hz) * 1e-9,
        first_row=start + 1,
    )
    logger.info(
        "回放预检 %s · %s/%s · 段 %d 行 [%d, %d) · %.2f Hz · 标称首末间隔 %.3f s",
        source["collection_source"],
        source["termination_reason"],
        source["final_termination_reason"],
        segment,
        start,
        end,
        hz,
        (end - start - 1) / hz,
    )
    trajectory = ReplayTrajectory(hz, targets, start, runtime.replay)
    if review:
        _review_workspace(runtime, trajectory, measured)
    return trajectory


def _select_replay_range(
    segments: list[list[int]], segment: int | None, rows: Sequence[int] | None
) -> tuple[int, int, int]:
    """返回段号和 Raw 半开区间。两个端点各自合格仍不足以证明中间没有断拍。"""
    if rows is not None:
        if segment is not None:
            raise ValueError("choose --segment or --rows")
        start, end = rows
        for index, (left, right) in enumerate(segments):
            if left <= start < end <= right:
                return index, start, end
        raise ValueError(
            f"replay cannot cross gaps or unconfirmed actions. Use --rows START STOP: {_format_ranges(segments)}"
        )
    if segment is None and len(segments) == 1:
        segment = 0
    if segment is None or not 0 <= segment < len(segments):
        raise ValueError(f"select a continuous range with --rows START STOP: {_format_ranges(segments)}")
    start, end = segments[segment]
    return segment, start, end


def _format_ranges(ranges):
    return ", ".join(f"[{a}, {b})" for a, b in ranges) or "无"


def _review_workspace(runtime: RealConfig, trajectory: ReplayTrajectory, measured: np.ndarray) -> None:
    """提示离散样本的末端越界区间，名义工作区不作为关节回放的硬限位。"""
    fk = XArm7Kinematics()
    bounds = runtime.environment.workspace.as_array()
    for label, values in (("提交目标", trajectory.targets), ("同拍实测", measured)):
        xyz = fk.forward_batch(values[:, :ARM_DOF])[:, :3, 3]
        outside = ((xyz < bounds[:, 0]) | (xyz > bounds[:, 1])).any(axis=1)
        if outside.any():
            ranges = row_ranges(outside, trajectory.raw_start_row)
            logger.warning("%s · 末端超出名义工作区 · %s", label, _format_ranges(ranges))


class ReplaySession:
    """回放单个连续段。准备、逐行提交、末行驻留和可选回位共享同一次授权。"""

    def __init__(self, runtime: RealConfig, episode: str | Path, *, segment=None, rows=None):
        self.runtime = runtime
        self.trajectory = load_replay_trajectory(episode, runtime, segment=segment, rows=rows)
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

        robot = self.robot = XArm7XHand(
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
            except commands.HandOvercurrent:
                robot.check_health()
                logger.warning("XHand 过流，本次回放结束。")
            except commands.OperationCancelled:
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
            raise commands.OperationCancelled("replay emergency stop during shutdown")

    def check_input(self) -> None:
        motion = self.motion
        _, stopped = self.keyboard.poll(timeout=0)
        motion.poll_termination()
        if not motion.operation_current(self.epoch):
            raise commands.OperationCancelled("replay cancelled")
        if stopped:
            self.robot.check_health()
            motion.hand_safety.require_ready()
            raise commands.RobotError("replay device stopped without operator input")

    def wait_for_feedback(self, deadline_ns: int) -> RobotState:
        """等待下一行或末行驻留时持续检查输入和反馈，返回最近一次实测。"""
        while True:
            state = self.robot.read_state()
            self.check_input()
            if issue := state.feedback_issue(self.runtime.arm, self.runtime.hand):
                self.motion.stop_signal.set()
                raise commands.RobotError(f"replay feedback: {issue}")
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                return state
            time.sleep(min(SERVICE_POLL_S, remaining_ns / 1e9))

    def play(self) -> None:
        trajectory = self.trajectory

        def log_failure(event: dict) -> None:
            logger.error("回放 Raw 行 %d 提交失败，%s", trajectory.raw_start_row + self.sent_count, event)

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
            submission = self.robot.send_action(
                command,
                arm_expires_ns=row_deadline_ns + commands.COMMAND_LEASE_NS,
                submit_by_ns=int(current.arm["timestamp_ns"][0]) + arm_max_age_ns,
                initial_state=current,
                on_failure=log_failure,
            )
            self.sent_count += 1
            assert submission is not None and submission.arm_published_ns is not None
            next_ns = submission.arm_published_ns + period_ns
        self.wait_for_feedback(time.monotonic_ns() + round(trajectory.settings.endpoint_dwell_s * 1e9))

    def wait_for_home(self) -> None:
        """已经停稳。H 只允许一次回位，S/Q/Esc 仍由键盘回调直接取消。"""
        robot, keyboard, epoch = self.robot, self.keyboard, self.epoch
        motion = self.motion
        keyboard.allow_start()
        logger.info("回放结束。H 回初始位后退出，S/Q 直接退出，Esc 急停。")
        while True:
            robot.service_idle()
            motion.hand_safety.require_ready()
            events, _ = keyboard.poll(timeout=0.05)
            if not motion.operation_current(epoch):
                robot.check_health()
                return
            if "h" in events and keyboard.accept_operation() == epoch:
                logger.info("正在回初始位…")
                home_robot(robot, cancel_epoch=epoch)
                logger.info("已回初始位。")
                return
