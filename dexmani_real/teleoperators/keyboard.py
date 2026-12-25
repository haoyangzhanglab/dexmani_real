import time
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.geometry.pose import Pose
from dexmani_real.robots.commands import ARM_HOLD, OperationCancelled, RobotCommand
from dexmani_real.ui.keyboard import KeyboardSession, standby_operation
from dexmani_real.utils import SERVICE_POLL_S, next_tick_ns, require, sampling_period_ns

JOG_KEY_PAIRS = (("w", "s"), ("d", "a"), ("up", "down"), ("left", "right"), ("i", "k"), ("j", "l"))
JOG_MOTION_KEYS = frozenset(key for pair in JOG_KEY_PAIRS for key in pair)
JOG_OVERRIDE_KEYS = frozenset({"q", "r", "esc"})
JOG_CONTROL_KEYS = JOG_MOTION_KEYS | JOG_OVERRIDE_KEYS

class KeyboardTeleoperator(KeyboardSession):
    operation_keys = frozenset({"r"})

    def __init__(self, runtime):
        from dexmani_real.kinematics.differential_ik import DifferentialIK, IKReference
        self.runtime, config = runtime, runtime.jog
        self.target_max_age_ns = int(config.target_max_age_s * 1e9)
        self.period_ns = sampling_period_ns(config.control_hz)
        require(self.period_ns < self.target_max_age_ns, "short jog target lifetime")
        self.solver = DifferentialIK(runtime)
        self.ik_reference: IKReference | None = None

    def start(self):
        self.robot.connect()
        self.robot.check_health()
        require(self.motion.operation_current(self.epoch), "startup cancelled", OperationCancelled)
        self.prepare_jog(self.epoch)
        home = "手、臂依次回位" if self.runtime.hand.enabled else "机械臂回位"
        print(f"点动就绪。WASD、方向键和 IJKL 点动，R {home}，Q 退出，Esc 急停。")
        print("松键时减速保持。拒解结束点动会话。")

    def prepare_jog(self, cancel_epoch):
        self.ik_reference = None
        self.robot.prepare_streaming(cancel_epoch, period_ns=self.period_ns)
        require(self.motion.streaming_allowed(cancel_epoch), "jog cancelled during preparation", OperationCancelled)
        self.send_target(None)
        self.tick_due_ns = time.monotonic_ns() + self.period_ns  # 启动或回位完成后都从同一入口重置点动时钟。

    def execute(self):
        self.start()
        while self.motion.accepts_operations:
            self.robot.service_idle()
            now_ns, scheduled_ns = time.monotonic_ns(), self.tick_due_ns
            if now_ns < scheduled_ns:
                time.sleep(min(SERVICE_POLL_S, (scheduled_ns - now_ns) / 1e9))
                continue
            self.tick_due_ns = next_tick_ns(scheduled_ns, self.period_ns, now_ns)
            self.keys.allow_start()
            events = self.keys.poll(timeout=0)
            if not self.motion.accepts_operations:
                return
            if self.handle_operation(events) or self.motion.stop_signal.is_set():
                continue
            self.step()

    def handle_operation(self, events) -> bool:
        if "r" not in events:
            return False
        if (epoch := self.keys.accept_operation()) is not None:
            standby_operation(self.robot, epoch)
            if self.motion.operation_current(epoch):
                self.prepare_jog(epoch)
        return True

    def send_target(self, target: np.ndarray | None, state=None):
        command = ARM_HOLD if target is None else RobotCommand(target)
        return self.robot.send_action(command, state=state, arm_expires_ns=time.monotonic_ns() + self.target_max_age_ns)

    def step(self) -> None:  # 仅在目标提交后推进 IK 参考，松键时减速保持。
        robot, keys, runtime = self.robot, self.keys, self.runtime
        pressed_keys = keys.snapshot() & JOG_CONTROL_KEYS
        with robot.motion.lock:
            if not robot.motion.accepts_operations or robot.motion.stop_signal.is_set():
                raise OperationCancelled("jog authority revoked")
        row = robot.read_state()
        row.require_feedback(runtime.arm, runtime.hand, stage="jog feedback rejected")
        if robot.arm_hold_pending:  # 纯臂目标可覆盖邮箱。先让伺服取走制动，未取走时也不刷新它的期限。
            return
        directions = np.array([(a in pressed_keys) - (b in pressed_keys) for a, b in JOG_KEY_PAIRS])
        if directions.any() and not pressed_keys & JOG_OVERRIDE_KEYS:
            step = self.solver.prepare_step(self.ik_reference, row.arm["qpos"], control_ns=time.monotonic_ns(),
                                            period_s=self.period_ns * 1e-9)
            pose = jog_pose(step.eef_pose, directions, runtime.jog, self.solver.limits.inner_workspace)
            qpos = self.solver.solve(pose, step)
            if keys.snapshot() & JOG_CONTROL_KEYS == pressed_keys:
                self.ik_reference = step.commit(self.send_target(qpos, row))
                return
        self.send_target(None)
        self.ik_reference = None

def jog_pose(command_pose: Pose, directions, config, workspace: np.ndarray) -> Pose:
    axes = directions.reshape(2, 3)
    scale = [config.delta_pos_m, config.delta_rpy_rad] / np.maximum(1, np.linalg.norm(axes, axis=1))
    dx, drpy = axes * scale[:, None]
    p = command_pose.p
    lo, hi = workspace.T  # 允许从内缩范围外逐步退回；无平移输入的轴保持原位。
    position, quaternion = np.clip(p + dx, np.minimum(lo, p), np.maximum(hi, p)), command_pose.q
    if drpy.any():
        rotation = Rotation.from_euler("xyz", drpy) * Rotation.from_quat(quaternion, scalar_first=True)
        quaternion = rotation.as_quat(scalar_first=True)
    return Pose(p=position, q=quaternion)
