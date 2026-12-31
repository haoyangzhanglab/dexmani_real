"""臂手联合目标须等上一目标的首次伺服成功回执。制动可立即覆盖，伺服不等待发布者。"""

import time
from typing import NamedTuple
import numpy as np
from dexmani_real.configs.real import FEEDBACK_CAPACITY
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import CommandExpired, OperationCancelled
from dexmani_real.utils import fields, reject_if, require, sample_is_fresh
from dexmani_real.utils.processes import SPAWN
from dexmani_real.utils.shared_memory import SharedMemoryRingBuffer, try_lock

READY_TIMEOUT_S, EXECUTOR_TIMEOUT_S = 15.0, 3.0
ARM_HOME_TIMEOUT_S = 60.0

ARM_STATE_DTYPE = np.dtype([
    ("qpos", "<f8", ARM_JOINT_SHAPE),
    ("qvel", "<f8", ARM_JOINT_SHAPE),
    ("timestamp_ns", "<u8"),
])

GOAL_DTYPE = np.dtype([
    *fields("command_id taken_ns expires_ns", "i8"),
    ("q_goal", "f8", ARM_JOINT_SHAPE),
    ("hold", "?"),
])

ARM_RECEIPT_FIELDS = fields("arm_taken_ns servo_started_ns servo_returned_ns", "i8") + [("servo_ok", "?")]

class HomeSegment(NamedTuple):
    """预检确定终点。轨迹由臂进程在伺服就绪后从实测状态生成。"""

    start: np.ndarray
    hand: np.ndarray
    plane: np.ndarray
    clearance_m: float
    duration_s: float
    hand_max_age_s: float | None = None
    lift_target: np.ndarray | None = None  # 留空时终点必须为配置的 HOME。

class ArmRequest(NamedTuple):
    deadline_ns: int
    home: HomeSegment | None = None

class ArmChannels:
    def __init__(self, motion: MotionAuthority):
        self.stop = motion.stop_signal
        self.emergency = motion.emergency_signal

        # device_claimed 在连接前置位，SDK 启动失败也要确认停止。
        self.closing, self.sdk_stop_handled, self.ready, self.device_claimed = (
            SPAWN.Event() for _ in range(4)
        )

        self.fault, self.stop_error, self.disconnect_error = (SPAWN.RawArray("c", 1024) for _ in range(3))
        self.stop_observed_ns = SPAWN.RawValue("q", 0)
        self.home_hand_stamp = SPAWN.RawValue("q", 0)

        # 先写原因再置 stop，父进程才不会读到上次的值。
        self.stop_reason = SPAWN.RawArray("c", 64)

        self.goal_lock = SPAWN.Lock()
        self.goal = SPAWN.RawArray("b", GOAL_DTYPE.itemsize)
        self.feedback = SharedMemoryRingBuffer(ARM_STATE_DTYPE, capacity=FEEDBACK_CAPACITY)
        self.results = SharedMemoryRingBuffer([("command_id", "i8"), *ARM_RECEIPT_FIELDS])

    def standstill_confirmed(self, cfg):
        stopped = self.stop.is_set() and self.sdk_stop_handled.is_set() and not self.stop_error.value
        return stopped and sample_is_fresh(
            self.stop_observed_ns.value, cfg.feedback_max_age_s, time.monotonic_ns(),
        )

    def publish_goal(self, attempt, publish_by_ns):
        command, expires_ns = attempt.command, attempt.arm_expires_ns
        publish_by_ns = min(publish_by_ns, expires_ns)
        with try_lock(self.goal_lock, max(0, publish_by_ns - time.monotonic_ns()) / 1e9) as acquired:
            require(acquired, "arm target publication expired waiting for mailbox", CommandExpired)
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE, count=1)
            previous = slot[0].copy()
            # 空邮箱的截止时间为零。旧目标即使已被取走，也不能越过它的有效期续租。
            if previous["expires_ns"]:
                if command.hand_qpos is not None and not self.servo_accepted(previous["command_id"]):
                    raise OperationCancelled("previous arm target has no successful servo reply")
                publish_by_ns = min(publish_by_ns, int(previous["expires_ns"]))

            # 持锁时写入仍不可见，超时或取消时可恢复旧目标。
            try:
                qpos = command.arm_qpos if command.arm_qpos is not None else 0.0
                slot[0] = (attempt.command_id, 0, expires_ns, qpos, command.arm_hold)
                if self.closing.is_set() or self.stop.is_set() or self.emergency.is_set():
                    raise OperationCancelled("arm target run cancelled")
                published_ns = time.monotonic_ns()
                reject_if(published_ns >= publish_by_ns, "arm target deadline expired", CommandExpired)
                return published_ns
            except BaseException:
                slot[0] = previous
                raise

    def clear_goal(self, *, deadline_ns):
        with try_lock(self.goal_lock, max(0, deadline_ns - time.monotonic_ns()) / 1e9) as acquired:
            require(acquired, "arm mailbox clear timed out", TimeoutError)
            np.frombuffer(self.goal, dtype=GOAL_DTYPE).fill(0)

    def servo_accepted(self, command_id):
        """首个 SDK 成功回执只能确认接收，物理停稳另看反馈。"""
        if not self.results.latest_sequence:
            return False
        result = self.results.latest_row()
        return result["command_id"] == command_id and bool(result["servo_ok"])

    def take_goal(self, active) -> tuple[np.void | None, bool]:
        """返回尚未生效的目标和是否首次取走。准入锁忙时沿用首次时间。"""
        with try_lock(self.goal_lock) as acquired:
            if not acquired:
                return None, False  # 父进程持锁时跳过本次读取，不阻塞伺服。
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]
            if not slot["expires_ns"] or (active is not None and active["command_id"] == slot["command_id"]):
                return None, False
            first_take = not slot["taken_ns"]
            if first_take:
                slot["taken_ns"] = time.monotonic_ns()
            return slot.copy(), first_take

    def admit_servo(self, command_id):
        # 与发布共用锁，避免按已替换的目标准入。锁不跨 SDK 调用。
        with try_lock(self.goal_lock) as acquired:
            if acquired and np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]["command_id"] == command_id:
                return time.monotonic_ns()
        return None
