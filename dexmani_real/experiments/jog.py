import time
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.configs.real import JogConfig, RealConfig
from dexmani_real.experiments.interactive import KeyboardSession, standby_operation
from dexmani_real.geometry.pose import Pose
from dexmani_real.kinematics import build_ik
from dexmani_real.robots.commands import ARM_HOLD, RobotCommand
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.utils import SERVICE_POLL_S, next_tick_ns, reject_if, require, sampling_period_ns

JOG_KEY_PAIRS = (
    ("w", "s"), ("d", "a"), ("up", "down"),
    ("left", "right"), ("i", "k"), ("j", "l"),
)
JOG_MOTION_KEYS = frozenset(key for pair in JOG_KEY_PAIRS for key in pair)
JOG_OVERRIDE_KEYS = frozenset({"q", "r", "esc"})
JOG_CONTROL_KEYS = JOG_MOTION_KEYS | JOG_OVERRIDE_KEYS

class KeyboardTeleoperator(KeyboardSession):
    operation_keys = frozenset({"r"})

    def __init__(self, runtime: RealConfig):
        self.runtime = runtime
        config = runtime.jog
        self.target_max_age_ns = int(config.target_max_age_s * 1e9)
        self.period_ns = sampling_period_ns(config.control_hz)
        require(self.period_ns < self.target_max_age_ns, "short jog target lifetime")

        self.solver = build_ik(runtime)

    def start(self) -> None:
        self.robot.connect()
        reject_if(self.robot.operation_cancelled(self.epoch), "startup cancelled", OperationCancelled)
        self.prepare_jog(self.epoch)

        print("点动就绪。WASD、方向键和 IJKL 点动，R 空手回位（检查桌面，必要时先抬臂），Q 退出，Esc 急停。")
        print("松键时减速保持。拒解结束点动会话。")

    def prepare_jog(self, cancel_epoch: int) -> None:
        self.ik_reference = None
        self.translation_anchor = None
        self.robot.prepare_streaming(cancel_epoch, period_ns=self.period_ns)
        require(
            self.motion.streaming_allowed(cancel_epoch),
            "jog cancelled during preparation",
            OperationCancelled,
        )
        self.send_target(None)
        self.tick_due_ns = time.monotonic_ns() + self.period_ns

    def execute(self) -> None:
        self.start()
        while self.motion.accepts_operations:
            self.robot.service_idle()
            now_ns = time.monotonic_ns()
            scheduled_ns = self.tick_due_ns
            if now_ns < scheduled_ns:
                time.sleep(min(SERVICE_POLL_S, (scheduled_ns - now_ns) / 1e9))
                continue

            self.tick_due_ns = next_tick_ns(scheduled_ns, self.period_ns, now_ns)

            self.keys.allow_start()
            events = self.keys.poll()
            if not self.motion.accepts_operations:
                return
            if self.handle_operation(events) or self.motion.stop_signal.is_set():
                continue

            self.step()

    def handle_operation(self, events: list[str]) -> bool:
        if "r" not in events:
            return False
        if (epoch := self.keys.accept_operation()) is not None:
            standby_operation(self.robot, epoch)
            if self.motion.operation_current(epoch):
                self.prepare_jog(epoch)
        return True

    def send_target(self, target: np.ndarray | None, state=None):
        command = ARM_HOLD if target is None else RobotCommand(target)
        return self.robot.send_action(
            command,
            state=state,
            arm_expires_ns=time.monotonic_ns() + self.target_max_age_ns,
            ik_tracking_limit_rad=self.solver.limits.max_tracking_error if target is not None else None,
        )

    def step(self) -> None:
        robot, keys, runtime = self.robot, self.keys, self.runtime
        pressed = keys.snapshot() & JOG_CONTROL_KEYS

        with robot.motion.lock:
            if not robot.motion.accepts_operations or robot.motion.stop_signal.is_set():
                raise OperationCancelled("jog authority revoked")
        state = robot.require_feedback(stage="jog feedback rejected")

        # 新的纯臂目标会覆盖邮箱，先让伺服取走制动指令，期间不续期。
        if robot.arm_hold_pending:
            return

        directions = np.array([(pos in pressed) - (neg in pressed) for pos, neg in JOG_KEY_PAIRS])
        if directions.any() and not pressed & JOG_OVERRIDE_KEYS:
            step = self.solver.prepare_step(
                self.ik_reference,
                state.arm["qpos"],
                control_ns=time.monotonic_ns(),
                period_s=self.period_ns * 1e-9,
            )
            pose = step.eef_pose
            anchor = None if directions[3:].any() else (self.translation_anchor or pose)
            target_pose = jog_pose(pose, directions, runtime.jog, self.solver.limits.inner_workspace)
            if anchor is not None:
                # 连续纯平移始终跟踪起始姿态，不能把上一拍的微调当作新姿态。
                target_pose = Pose(target_pose.p, anchor.q)
            target_qpos = self.solver.solve(target_pose, step)

            # 求解期间可能已经松键，只有实际提交后才推进参考。
            if keys.snapshot() & JOG_CONTROL_KEYS == pressed:
                submission = self.send_target(target_qpos, state)
                self.ik_reference = step.commit(submission)
                self.translation_anchor = anchor
                return

        self.send_target(None)
        self.ik_reference = None
        self.translation_anchor = None

def jog_pose(command_pose: Pose, directions: np.ndarray, config: JogConfig, workspace: np.ndarray) -> Pose:
    axes = directions.reshape(2, 3)
    scale = [config.delta_pos_m, config.delta_rpy_rad] / np.maximum(1, np.linalg.norm(axes, axis=1))
    delta_m, delta_rpy_rad = axes * scale[:, None]

    # 从内缩范围外逐步退回时，无平移输入的轴保持原位。
    p = command_pose.p
    lower_m, upper_m = workspace.T
    position = np.clip(p + delta_m, np.minimum(lower_m, p), np.maximum(upper_m, p))

    quat_wxyz = command_pose.q
    if delta_rpy_rad.any():
        delta_rotation = Rotation.from_euler("xyz", delta_rpy_rad)
        rotation = Rotation.from_quat(quat_wxyz, scalar_first=True)
        quat_wxyz = (delta_rotation * rotation).as_quat(scalar_first=True)
    return Pose(p=position, q=quat_wxyz)
