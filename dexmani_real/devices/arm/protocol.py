"""臂手联合目标不能抢占未取走的目标。制动仍可立即覆盖，伺服不等待发布者。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.devices.commands import CommandExpired, OperationCancelled, RobotCommand
from dexmani_real.geometry.robot_model import ARM_JOINT_SHAPE
from dexmani_real.utils.ipc import SPAWN, try_lock

# startup 和 prepare 的基础等待预算。
READY_TIMEOUT_S = 15.0
EXECUTOR_TIMEOUT_S = 3.0
STANDSTILL_DWELL_S = 0.30
HOME_POSITION_TOLERANCE_RAD = 0.02

ARM_STATE_DTYPE = np.dtype(
    [("qpos", "<f8", ARM_JOINT_SHAPE), ("qvel", "<f8", ARM_JOINT_SHAPE), ("timestamp_ns", "<u8")]
)

GOAL_DTYPE = np.dtype(
    [
        ("published_ns", "<i8"),
        ("taken_ns", "<i8"),
        ("hold", "?"),
        ("expires_ns", "<i8"),
        ("q_goal", "<f8", ARM_JOINT_SHAPE),
    ]
)


@dataclass(frozen=True)
class PrepareRequest:
    deadline_ns: int


@dataclass(frozen=True)
class PhysicalStopRequest:
    deadline_ns: int


@dataclass(frozen=True)
class HomeRequest:
    deadline_ns: int
    samples: np.ndarray
    hand_max_age_s: float | None  # 启用手部时，臂回位期间持续核对手部反馈时效。


class ArmChannels:
    def __init__(self, *, stop_signal, emergency_signal):
        self.stop, self.emergency = stop_signal, emergency_signal
        self.closing, self.sdk_stop_handled, self.ready = (SPAWN.Event() for _ in range(3))
        self.device_claimed = SPAWN.Event()  # Owner 已取得排他锁并进入 SDK 启动。
        self.fault = SPAWN.Array("c", 1024, lock=False)
        self.stop_failed = SPAWN.Event()
        self.stop_error = SPAWN.Array("c", 1024, lock=False)
        self.stop_observed = SPAWN.Event()
        self.stop_observed_ns = SPAWN.RawValue("q", 0)
        self.disconnect_error = SPAWN.Array("c", 1024, lock=False)
        # 仅 Owner 写；先写原因再置 stop，接纳新操作时清除。
        self.stop_reason = SPAWN.Array("c", 64, lock=False)
        self.home_hand_stamp = SPAWN.Value("q", 0)
        self.goal_lock, self.status_lock = SPAWN.Lock(), SPAWN.Lock()
        self.goal = SPAWN.RawArray("b", GOAL_DTYPE.itemsize)
        # 父进程按需保留整轮回执。未开记录时只在停稳后补记末次提交。
        self.record_goals = False
        self.goal_takes: dict[int, int] = {}
        self.status = SPAWN.RawArray("b", ARM_STATE_DTYPE.itemsize)

    def publish_goal(self, command: RobotCommand, *, expires_ns: int, publish_by_ns: int) -> int:
        publish_by_ns = min(publish_by_ns, expires_ns)
        with try_lock(self.goal_lock, max(0, publish_by_ns - time.monotonic_ns()) / 1e9) as acquired:
            if not acquired:
                raise CommandExpired("arm target publication expired waiting for mailbox")
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE, count=1)
            previous = slot[0].copy()
            if command.hand_qpos is not None and previous["published_ns"] and not previous["taken_ns"]:
                raise OperationCancelled("previous arm target still pending in mailbox")
            # 即使 Owner 已取走旧目标，也不能越过它的有效期续租。
            if previous["expires_ns"]:
                publish_by_ns = min(publish_by_ns, int(previous["expires_ns"]))
            # 持锁时新值对 Owner 不可见。写完才判定提交，失败时恢复原槽。
            try:
                qpos = command.arm_qpos if command.arm_qpos is not None else 0.0
                slot[0] = (0, 0, command.arm_hold, expires_ns, qpos)
                if self.closing.is_set() or self.stop.is_set() or self.emergency.is_set():
                    raise OperationCancelled("arm target run cancelled")
                published_ns = time.monotonic_ns()
                if published_ns >= publish_by_ns:
                    raise CommandExpired("arm target deadline expired")
                slot[0]["published_ns"] = published_ns
                if self.record_goals and previous["published_ns"]:
                    self.goal_takes[int(previous["published_ns"])] = int(previous["taken_ns"])
                return published_ns
            except BaseException:
                slot[0] = previous
                raise

    def clear_goal(self, *, deadline_ns):
        """调用方已停止旧发布者；停止态持锁完成清空，不执行 SDK。"""
        with try_lock(self.goal_lock, max(0, deadline_ns - time.monotonic_ns()) / 1e9) as acquired:
            if not acquired:
                raise TimeoutError("arm mailbox clear timed out")
            np.frombuffer(self.goal, dtype=GOAL_DTYPE).fill(0)
            self.goal_takes.clear()

    def last_goal_taken(self, *, stopped: bool = False) -> bool:
        """恢复前核对制动已取走，停稳后补记末拍。锁忙时保持未知，不阻塞伺服。"""
        with try_lock(self.goal_lock) as acquired:
            if not acquired:
                return False
            goal = np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]
            if goal["published_ns"] and (stopped or (self.record_goals and goal["taken_ns"])):
                self.goal_takes[int(goal["published_ns"])] = int(goal["taken_ns"])
            return bool(goal["taken_ns"])

    def take_goal(self):
        with try_lock(self.goal_lock) as acquired:
            if not acquired:
                return None  # 父进程持锁时跳过本次读取，不阻塞伺服。
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]
            if not slot["published_ns"] or slot["taken_ns"]:
                return None
            slot["taken_ns"] = time.monotonic_ns()
            return slot.copy()

    def read_status(self, *, timeout_s) -> np.ndarray:
        with try_lock(self.status_lock, timeout_s) as acquired:
            if not acquired:
                raise TimeoutError("arm feedback snapshot lock unavailable")
            snapshot = bytes(self.status)
        return np.frombuffer(snapshot, dtype=ARM_STATE_DTYPE)

    def publish_status(self, status):
        # 发布竞争不能阻塞 owner 的停止或伺服。
        with try_lock(self.status_lock) as acquired:
            if acquired:
                np.frombuffer(self.status, dtype=ARM_STATE_DTYPE)[0] = status
