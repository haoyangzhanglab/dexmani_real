"""键盘笛卡尔点动与回零。"""

import logging
import time
from collections.abc import Callable, Iterable
from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.control.ik import (
    IKReference,
    IKReferenceError,
    IKResult,
    IKSolver,
    prepare_reference,
)
from dexmani_real.geometry.pose import Pose, quat_multiply
from dexmani_real.robot.commands import OperationCancelled, RobotCommand
from dexmani_real.robot.home import (
    HomeConfigurationError,
    HomePathRejected,
    home_robot,
)
from dexmani_real.robot.system import Robot, validate_robot_config
from dexmani_real.runtime.keyboard import JOG_KEY_PAIRS, JOG_MOTION_KEYS, Keyboard
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.observation import check_device_feedback
from dexmani_real.runtime.state import SessionState
from dexmani_real.runtime.teleop_timing import TeleopTiming
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import (
    add_submission_timing,
    next_tick_ns,
    sampling_clock_ns,
)

logger = logging.getLogger(__name__)

JOG_CONTROL_KEYS = JOG_MOTION_KEYS | {"q", "r", "esc"}


class KeyboardTeleop:
    def __init__(self, runtime, *, timing_output=None):
        self.runtime = runtime
        self.timing_output = timing_output

    def run(self):
        configure_logging()
        validate_robot_config(self.runtime)
        config = self.runtime.keyboard_teleop
        config.validate()
        self.period_ns = sampling_clock_ns(config.control_hz)
        lease_ns = int(config.target_max_age_s * 1e9)
        if self.period_ns >= lease_ns:
            raise ValueError(
                f"keyboard_teleop.control_hz gives a {self.period_ns} ns period, which must be "
                f"shorter than the keyboard_teleop.target_max_age_s command lease ({lease_ns} ns)"
            )
        solver = IKSolver(
            self.runtime.arm, self.runtime.environment,
            target_speed=np.deg2rad(self.runtime.motion.ik_target_speed_deg_s),
        )
        workspace = solver.workspace
        margin = config.workspace_command_margin_m
        lower, upper = workspace[:, 0] + margin, workspace[:, 1] - margin
        if np.any(lower >= upper):
            raise ValueError("keyboard workspace command margin leaves no interior workspace")
        timing = (
            TeleopTiming(
                self.timing_output, mode="keyboard", control_hz=config.control_hz,
                arm=self.runtime.arm, motion=self.runtime.motion,
            ) if self.timing_output is not None else None
        )
        if timing is not None:
            timing.add(
                "config", delta_pos_m=config.delta_pos_m, delta_rpy_rad=config.delta_rpy_rad,
                target_max_age_s=config.target_max_age_s, hand_enabled=self.runtime.hand.enabled,
            )
        self.jog = CartesianJog(solver, config, (lower, upper), timing=timing)
        self.runtime_state = SessionState()
        self.robot = Robot(
            self.runtime.arm, self.runtime.hand, runtime_state=self.runtime_state,
            timing=timing,
        )

        self.keys = Keyboard(
            estop_callback=self.runtime_state.request_emergency_stop,
            bindings={'q': self.runtime_state.request_quit},
            timing=timing,
        )
        clean = False
        shutdown_clean = False
        try:
            try:
                self.start()
                clean = self.run_control_loop()
                self.robot.check()
            except OperationCancelled as exc:
                self.robot.check()
                logger.info("Keyboard teleop cancelled: %s", exc)
                clean = bool(self.runtime_state.quit_requested)
        except KeyboardInterrupt:
            self.runtime_state.request_emergency_stop()
            raise
        finally:
            close_errors = close_runtime(self.runtime_state, self.robot, keyboard=self.keys)
            shutdown_clean = not close_errors
            try:
                if timing is not None:
                    try:
                        timing.write()
                    except Exception:
                        logger.exception("keyboard timing output failed")
                        shutdown_clean = False
            finally:
                for stage, error in close_errors:
                    logger.error("%s failed", stage, exc_info=(type(error), error, error.__traceback__))
        return int(
            not clean or not shutdown_clean
            or self.runtime_state.estop_request
        )

    def start(self):
        startup_epoch = self.runtime_state.cancel_epoch
        self.keys.start()
        self.keys.check_health()
        self.robot.check_services = self.check_services
        self.robot.connect()
        self.robot.check()
        if not self.runtime_state.operation_current(startup_epoch):
            raise OperationCancelled("startup cancelled")
        self.prepare_jog(startup_epoch)
        print(
            "WASD、方向键和 IJKL 用于点动。按 Q 退出，按 Esc 急停。"
            + ("按 R 先让灵巧手回零，再让机械臂回零。" if self.runtime.hand.enabled else "按 R 让机械臂回零。")
        )
        print(
            "点动就绪。松开所有点动键或点动目标被拒绝时，机械臂减速停稳并保持位置。"
            "关节反馈或控制参考失效时，程序停止机械臂。"
        )
        self.tick_due_ns = time.monotonic_ns() + self.period_ns

    def check_services(self) -> None:
        self.keys.check_health()

    def prepare_jog(self, cancel_epoch):
        self.jog.clear_reference()
        self.robot.prepare_streaming(cancel_epoch)
        if not (self.runtime_state.operation_current(cancel_epoch) and not self.runtime_state.stop_signal.is_set()):
            raise OperationCancelled("jog cancelled during preparation")
        self.robot.send_action(
            RobotCommand(arm_hold=True),
            expires_ns=time.monotonic_ns() + int(self.runtime.keyboard_teleop.target_max_age_s * 1e9),
        )
        logger.info("Keyboard jog ready")

    def run_control_loop(self):
        while not self.runtime_state.quit_requested:
            while time.monotonic_ns() < self.tick_due_ns:
                self.robot.service_idle()
                remaining_ns = self.tick_due_ns - time.monotonic_ns()
                if remaining_ns > 0:
                    time.sleep(min(0.005, remaining_ns / 1e9))
            scheduled_ns = self.tick_due_ns
            self.tick_due_ns = next_tick_ns(scheduled_ns, self.period_ns, time.monotonic_ns())
            self.robot.service_feedback()
            self.keys.allow_start()
            events = self.keys.poll(self.runtime_state, timeout=0)[0]
            if self.runtime_state.estop_request:
                break
            if self.runtime_state.quit_requested:
                return True

            if self.handle_operation(events):
                continue
            if self.runtime_state.stop_signal.is_set():
                continue
            timing = self.jog.timing
            if timing is not None:
                missed_slots = (self.tick_due_ns - scheduled_ns) // self.period_ns - 1
                if missed_slots > 0:
                    timing.add("control_miss", scheduled_ns=scheduled_ns, slots=missed_slots)
            self.jog.step(
                self.robot, self.keys, self.runtime_state, self.runtime,
                scheduled_ns=scheduled_ns,
            )
        return bool(self.runtime_state.quit_requested)

    def handle_operation(self, events) -> bool:
        if "r" not in events:
            return False
        epoch = self.keys.accept_operation(self.runtime_state)
        if epoch is not None:
            self.run_home(epoch)
        return True

    def run_home(self, expected_cancel_epoch) -> None:
        with self.runtime_state.motion_lock:
            if not self.runtime_state.operation_current(expected_cancel_epoch):
                logger.info("Ignored revoked HOME intent")
                return
            self.runtime_state.stop_signal.set()
            cancel_epoch = self.runtime_state.cancel_epoch
        logger.info("Returning home..." if self.runtime.hand.enabled else "Returning arm home...")

        def cancelled():
            self.robot.check()
            return not self.runtime_state.requests_allow_motion()

        try:
            home_robot(
                self.runtime_state, self.robot,
                environment=self.runtime.environment,
                cancel_epoch=cancel_epoch,
                cancel_requested=cancelled,
            )
        except HomeConfigurationError as exc:
            self.robot.check()
            logger.warning("本次 HOME 未完成：%s", exc)
        except HomePathRejected as exc:
            self.robot.check()
            logger.warning(
                "机械臂 HOME 路径不可行（%s）。可使用 Jog 手动调整姿态后再次按 R。",
                exc,
            )
        else:
            logger.info("HOME completed")
        if not self.runtime_state.operation_current(cancel_epoch):
            return
        self.prepare_jog(cancel_epoch)
        self.tick_due_ns = time.monotonic_ns() + self.period_ns


class CartesianJog:
    """持有提交参考；下一次增量从已提交解的 FK 出发。"""

    def __init__(self, solver, config, bounds, *, timing=None):
        self.solver = solver
        self.config = config
        self.position_lower, self.position_upper = bounds
        self.ik_reference = None
        self.rejection_reason = None
        self.timing = timing
        self.target_rejection: Callable[[np.ndarray], str | None] | None = None

    def clear_reference(self):
        self.ik_reference = None

    def step(self, robot, keys, state, runtime, *, scheduled_ns=None):
        """发布点动目标或减速保持；故障由会话边界记录、撤权并收尾。"""
        timing = self.timing
        trace_control_ns = time.monotonic_ns() if timing is not None else None
        pressed_keys = keys.snapshot() & JOG_CONTROL_KEYS
        with state.motion_lock:
            if not (state.requests_allow_motion() and not state.stop_signal.is_set()):
                raise OperationCancelled("jog authority revoked")

        row = robot.read_state()
        if timing is not None:
            timing.add(
                "control_tick", timestamp_ns=trace_control_ns, scheduled_ns=scheduled_ns,
                observation_ns=time.monotonic_ns(), arm_feedback_ns=int(row.arm["timestamp_ns"][0]),
                keys=sorted(pressed_keys),
            )
        issues = check_device_feedback(row, runtime)
        if issues:
            raise OperationCancelled("jog feedback rejected: " + "; ".join(issues))
        target = None
        rejection_reason = None
        if jog_motion_requested(pressed_keys):
            compute_ns = time.monotonic_ns()
            try:
                result, anchor = self.propose(
                    pressed_keys,
                    row.arm["qpos"][0],
                    control_ns=compute_ns,
                    trace_control_ns=trace_control_ns,
                )
            except IKReferenceError as exc:
                if timing is not None:
                    timing.add(
                        "ik", timestamp_ns=compute_ns, control_ns=trace_control_ns,
                        finished_ns=time.monotonic_ns(), rejection_reason=str(exc),
                    )
                raise OperationCancelled(str(exc)) from exc
            if result.qpos is None:
                rejection_reason = result.reason
            elif keys.snapshot() & JOG_CONTROL_KEYS == pressed_keys:
                target = result.qpos
        if rejection_reason is not None and rejection_reason != self.rejection_reason:
            logger.warning(
                "Jog target rejected; braking and holding: %s", rejection_reason
            )
        self.rejection_reason = rejection_reason
        if target is not None:
            issues = check_device_feedback(row, runtime)
            if issues:
                raise OperationCancelled(
                    "jog mapping sources expired: " + "; ".join(issues)
                )
        command = RobotCommand(arm_qpos=target, arm_hold=target is None)
        submit_start_ns = time.monotonic_ns()
        arm_published_ns = None
        failure: dict = {}
        try:
            arm_published_ns = robot.send_action(
                command,
                expires_ns=submit_start_ns + int(self.config.target_max_age_s * 1e9),
                on_failure=failure.update if timing is not None else None,
            )
        finally:
            if timing is not None:
                add_submission_timing(
                    timing, "arm_submit", timestamp_ns=submit_start_ns, control_ns=trace_control_ns,
                    finished_ns=time.monotonic_ns(), arm_published_ns=failure.get("arm_published_ns", arm_published_ns),
                    goal_qpos=command.arm_qpos, hold=command.arm_hold,
                    accepted=arm_published_ns is not None, rejection_reason=rejection_reason,
                )
        if target is not None:
            self.ik_reference = IKReference(
                cast(np.ndarray, command.arm_qpos), anchor, cast(int, arm_published_ns)
            )
        else:
            self.clear_reference()

    def propose(
        self, pressed_keys, measured_qpos, *, control_ns, trace_control_ns=None
    ) -> tuple[IKResult, np.ndarray]:
        measured, command, anchor, h = prepare_reference(
            self.solver,
            self.ik_reference,
            measured_qpos,
            control_ns=control_ns,
            period_s=1 / self.config.control_hz,
        )
        baseline_pose = self.solver.compute_eef_pose_base(command)
        dx, drpy = jog_delta(
            pressed_keys, self.config.delta_pos_m, self.config.delta_rpy_rad
        )
        pose = jog_pose(
            baseline_pose,
            dx,
            drpy,
            self.position_lower,
            self.position_upper,
        )
        result = self.solver.solve(pose, command, anchor, h=h)
        if result.qpos is not None and self.target_rejection is not None:
            reason = self.target_rejection(result.qpos)
            if reason is not None:
                result = IKResult(qpos=None, reason=reason)
        if self.timing is not None:
            self.timing.add(
                "ik", timestamp_ns=control_ns, control_ns=trace_control_ns,
                finished_ns=time.monotonic_ns(), desired_position_m=pose.p, desired_quat_wxyz=pose.q,
                h_s=h, reference_qpos=command, measured_qpos=measured, goal_qpos=result.qpos,
                rejection_reason=None if result.qpos is not None else result.reason,
            )
        return result, anchor


def jog_motion_requested(active_keys: Iterable[str]) -> bool:
    keys = frozenset(active_keys)
    if keys.intersection({"r", "q", "esc"}):
        return False
    return any(
        (positive in keys) != (negative in keys) for positive, negative in JOG_KEY_PAIRS
    )


def jog_pose(
    command_pose: Pose,
    dx: np.ndarray,
    drpy: np.ndarray,
    position_lower: np.ndarray,
    position_upper: np.ndarray,
) -> Pose:
    p = command_pose.p
    # 允许从内缩范围外逐步退回；无平移输入的轴保持原位。
    lower = np.minimum(position_lower, p)
    upper = np.maximum(position_upper, p)
    position = np.clip(p + dx, lower, upper)
    rotating = bool(np.any(drpy != 0.0))
    quaternion = command_pose.q
    if rotating:
        delta_quaternion = Rotation.from_euler("xyz", drpy).as_quat()[[3, 0, 1, 2]]
        quaternion = quat_multiply(delta_quaternion, quaternion)
    return Pose(p=position, q=quaternion)


def jog_delta(
    pressed_keys: Iterable[str],
    delta_pos: float,
    delta_rpy: float,
) -> tuple[np.ndarray, np.ndarray]:
    keys = frozenset(pressed_keys)
    directions = np.array(
        [
            int(positive in keys) - int(negative in keys)
            for positive, negative in JOG_KEY_PAIRS
        ],
        dtype=np.float64,
    )
    dx, drpy = directions[:3], directions[3:]
    dx *= delta_pos / max(1.0, float(np.linalg.norm(dx)))
    drpy *= delta_rpy / max(1.0, float(np.linalg.norm(drpy)))
    return dx, drpy
