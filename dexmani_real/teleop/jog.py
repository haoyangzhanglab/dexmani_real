"""键盘笛卡尔点动与回零。"""

import logging
import time
from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.configs.real import RealConfig
from dexmani_real.control.ik import IKReference, IKReferenceError, IKSolver
from dexmani_real.devices.arm.standstill import ArmStandstillTracker
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.commands import ARM_HOLD, OperationCancelled, RobotCommand
from dexmani_real.devices.robot import Robot
from dexmani_real.geometry.pose import WXYZ_TO_XYZW, XYZW_TO_WXYZ, Pose
from dexmani_real.runtime.lifecycle import close_runtime
from dexmani_real.runtime.session import operator_home
from dexmani_real.ui.keyboard import Keyboard
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import next_tick_ns

logger = logging.getLogger(__name__)

JOG_KEY_PAIRS = (("w", "s"), ("d", "a"), ("up", "down"), ("left", "right"), ("i", "k"), ("j", "l"))
JOG_MOTION_KEYS = frozenset(key for pair in JOG_KEY_PAIRS for key in pair)
JOG_OVERRIDE_KEYS = frozenset({"q", "r", "esc"})
JOG_CONTROL_KEYS = JOG_MOTION_KEYS | JOG_OVERRIDE_KEYS


class KeyboardJog:
    operation_keys = frozenset({"r"})

    def __init__(self, runtime: RealConfig):
        runtime.validate_robot()
        self.runtime = runtime
        config = runtime.jog
        self.period_ns = config.validate()
        self.target_max_age_ns = int(config.target_max_age_s * 1e9)
        self.solver = IKSolver(runtime)
        self.target_rejection: Callable[[np.ndarray], str | None] | None = None
        self.ik_reference: IKReference | None = None
        self.rejection_reason: str | None = None
        self._tracking_stop: ArmStandstillTracker | None = None

    def run(self, termination_requested: Callable[[], bool] | None = None) -> int:
        configure_logging()
        self.motion = MotionAuthority(termination_requested=termination_requested)
        self.robot = Robot(self.runtime.arm, self.runtime.hand, motion=self.motion, check_services=self.check_services)

        self.keys = Keyboard(self.motion, bindings={"q": self.motion.request_quit}, operation_keys=self.operation_keys)
        try:
            try:
                self.start()
                self.run_control_loop()
            except (OperationCancelled, IKReferenceError) as exc:
                logger.info("Keyboard jog cancelled: %s", exc)
            self.robot.check_health()
            clean = self.motion.quit_requested
        except KeyboardInterrupt:
            self.motion.request_emergency_stop()
            raise
        finally:
            close_errors = close_runtime(self.motion, self.robot, keyboard=self.keys)
            for stage, error in close_errors:
                logger.error("%s failed", stage, exc_info=error)
        return int(not clean or bool(close_errors) or self.motion.estop_request)

    def start(self):
        startup_epoch = self.motion.cancel_epoch
        self.keys.start()
        self.robot.connect()
        self.robot.check_health()
        if not self.motion.operation_current(startup_epoch):
            raise OperationCancelled("startup cancelled")
        self.prepare_jog(startup_epoch)
        home = "手、臂依次回位" if self.runtime.hand.enabled else "机械臂回位"
        print(f"点动就绪。WASD、方向键和 IJKL 点动，R {home}，Q 退出，Esc 急停。")
        print("松键或拒解时减速保持。触发跟踪保护后请松开点动键，待停稳后重新按键。")

    def check_services(self) -> None:
        self.motion.poll_termination()
        self.keys.check_health()

    def prepare_jog(self, cancel_epoch):
        self.ik_reference = None
        self.robot.prepare_streaming(cancel_epoch, control_hz=self.runtime.jog.control_hz)
        if not self.motion.streaming_allowed(cancel_epoch):
            raise OperationCancelled("jog cancelled during preparation")
        self.send_target(None)
        # 启动、回位和标定完成后都从同一入口重置点动时钟。
        self.tick_due_ns = time.monotonic_ns() + self.period_ns

    def run_control_loop(self) -> None:
        while self.motion.accepts_operations:
            self.robot.service_idle()
            now_ns = time.monotonic_ns()
            scheduled_ns = self.tick_due_ns
            if now_ns < scheduled_ns:
                time.sleep(min(0.005, (scheduled_ns - now_ns) / 1e9))
                continue
            self.tick_due_ns = next_tick_ns(scheduled_ns, self.period_ns, now_ns)
            self.keys.allow_start()
            events = self.keys.poll(timeout=0)[0]
            if not self.motion.accepts_operations:
                return
            if self.handle_operation(events) or self.motion.stop_signal.is_set():
                continue
            self.step()

    def handle_operation(self, events) -> bool:
        if "r" not in events:
            return False
        cancel_epoch = self.keys.accept_operation()
        if cancel_epoch is None:
            return True
        operator_home(self.robot, self.runtime.environment, cancel_epoch)
        if self.motion.operation_current(cancel_epoch):
            self.prepare_jog(cancel_epoch)
        return True

    def send_target(self, target: np.ndarray | None):
        command = ARM_HOLD if target is None else RobotCommand(target)
        return self.robot.send_action(command, expires_ns=time.monotonic_ns() + self.target_max_age_ns)

    def step(self) -> None:
        """仅在目标提交后推进 IK 参考，松键或拒解时减速保持。"""
        robot, keys, runtime = self.robot, self.keys, self.runtime
        pressed_keys = keys.snapshot() & JOG_CONTROL_KEYS
        with robot.motion.lock:
            if not robot.motion.accepts_operations or robot.motion.stop_signal.is_set():
                raise OperationCancelled("jog authority revoked")

        row = robot.read_state()
        row.require_feedback(runtime.arm, runtime.hand, stage="jog feedback rejected")
        # 纯臂目标可覆盖邮箱。先让伺服取走制动，未取走时也不刷新它的期限。
        if robot.arm_hold_pending:
            return
        if self._tracking_stop is not None:
            settled = self._tracking_stop.observe(row.arm, observed_ns=time.monotonic_ns())
            if settled and not pressed_keys & JOG_MOTION_KEYS:
                self._tracking_stop = None
                self.rejection_reason = None
                logger.info("机械臂已停稳，可重新按键点动。")
            self.send_target(None)
            return
        target = None
        rejection_reason = None
        period_s = 1 / runtime.jog.control_hz
        delta = jog_delta(pressed_keys, runtime.jog.delta_pos_m, runtime.jog.delta_rpy_rad)
        if delta is not None:
            step = self.solver.prepare_step(
                self.ik_reference, row.arm["qpos"][0], control_ns=time.monotonic_ns(), period_s=period_s
            )
            pose = jog_pose(self.solver.eef_pose(step.command), *delta, self.solver.inner_workspace)
            result = self.solver.solve(pose, step)
            target, rejection_reason = result.qpos, result.reason
            if target is not None and self.target_rejection is not None:
                rejection_reason = self.target_rejection(target)
            if rejection_reason is not None or keys.snapshot() & JOG_CONTROL_KEYS != pressed_keys:
                target = None
        if rejection_reason == "ik_tracking_limit":
            logger.warning("触发关节跟踪保护，请松开点动键并等待停稳。")
            self._tracking_stop = ArmStandstillTracker(runtime.arm)
        elif rejection_reason is not None and rejection_reason != self.rejection_reason:
            logger.warning("Jog target rejected; braking and holding: %s", rejection_reason)
        self.rejection_reason = rejection_reason
        if target is not None:
            row.require_feedback(runtime.arm, runtime.hand, stage="jog mapping sources expired")
        submission = self.send_target(target)
        if target is None:
            self.ik_reference = None
        else:
            self.ik_reference = IKReference.from_submission(
                submission, step.anchor, self.ik_reference, period_s=period_s
            )


def jog_delta(keys: frozenset[str], delta_pos: float, delta_rpy: float) -> tuple[np.ndarray, np.ndarray] | None:
    """返回平移和旋转增量。无有效点动时返回 None，让控制循环减速保持。"""
    if not keys or keys & JOG_OVERRIDE_KEYS:
        return None
    directions = np.array(
        [int(positive in keys) - int(negative in keys) for positive, negative in JOG_KEY_PAIRS], dtype=np.float64
    )
    if not directions.any():
        return None
    dx, drpy = directions[:3], directions[3:]
    dx *= delta_pos / max(1.0, float(np.linalg.norm(dx)))
    drpy *= delta_rpy / max(1.0, float(np.linalg.norm(drpy)))
    return dx, drpy


def jog_pose(command_pose: Pose, dx: np.ndarray, drpy: np.ndarray, workspace: np.ndarray) -> Pose:
    p = command_pose.p
    # 允许从内缩范围外逐步退回；无平移输入的轴保持原位。
    lo, hi = workspace.T
    position = np.clip(p + dx, np.minimum(lo, p), np.maximum(hi, p))
    quaternion = command_pose.q
    if drpy.any():
        rotation = Rotation.from_euler("xyz", drpy) * Rotation.from_quat(quaternion[WXYZ_TO_XYZW])
        quaternion = rotation.as_quat()[XYZW_TO_WXYZ]
    return Pose(p=position, q=quaternion)
