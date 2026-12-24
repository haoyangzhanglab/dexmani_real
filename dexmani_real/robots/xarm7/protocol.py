"""臂手联合目标须等上一目标的首次伺服成功回执。制动可立即覆盖，伺服不等待发布者。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE
from dexmani_real.robots.commands import (
    ARM_RECEIPT_FIELDS,
    CommandExpired,
    FeedbackUnavailable,
    OperationCancelled,
    RobotCommand,
)
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer, try_lock
from dexmani_real.utils.timing import sample_is_fresh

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
        ("command_id", "<i8"),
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
        self.goal_lock = SPAWN.Lock()
        self.goal = SPAWN.RawArray("b", GOAL_DTYPE.itemsize)
        self.feedback = SharedMemoryRingBuffer(ARM_STATE_DTYPE)
        self.results = SharedMemoryRingBuffer([("command_id", "i8"), *ARM_RECEIPT_FIELDS])
        self.record_receipts = False
        self.receipts: dict[int, dict] = {}
        self.result_cursor = 0

    def collect_receipts(self):
        stop = self.results.latest_sequence
        if self.record_receipts:
            for seq in range(self.result_cursor + 1, stop + 1):
                result = self.results.read_sequence(seq)
                self.receipts[result.pop("command_id")] = result
        self.result_cursor = stop

    def publish_goal(self, command: RobotCommand, *, command_id: int, expires_ns: int, publish_by_ns: int) -> int:
        self.collect_receipts()
        publish_by_ns = min(publish_by_ns, expires_ns)
        with try_lock(self.goal_lock, max(0, publish_by_ns - time.monotonic_ns()) / 1e9) as acquired:
            if not acquired:
                raise CommandExpired("arm target publication expired waiting for mailbox")
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE, count=1)
            previous = slot[0].copy()
            if (
                command.hand_qpos is not None
                and previous["published_ns"]
                and not self.servo_accepted(previous["command_id"])
            ):
                raise OperationCancelled("previous arm target has no successful servo reply")
            # 即使 Owner 已取走旧目标，也不能越过它的有效期续租。
            if previous["expires_ns"]:
                publish_by_ns = min(publish_by_ns, int(previous["expires_ns"]))
            # 持锁时新值对 Owner 不可见。写完才判定提交，失败时恢复原槽。
            try:
                qpos = command.arm_qpos if command.arm_qpos is not None else 0.0
                slot[0] = (command_id, 0, 0, command.arm_hold, expires_ns, qpos)
                if self.closing.is_set() or self.stop.is_set() or self.emergency.is_set():
                    raise OperationCancelled("arm target run cancelled")
                published_ns = time.monotonic_ns()
                if published_ns >= publish_by_ns:
                    raise CommandExpired("arm target deadline expired")
                slot[0]["published_ns"] = published_ns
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
            self.receipts.clear()
            self.result_cursor = self.results.latest_sequence

    def servo_accepted(self, command_id):
        """制动和上一条联合目标都需要首个 SDK 成功回执。物理停稳另看反馈。"""
        result = self.results.latest()
        return result is not None and result[0]["command_id"] == command_id and result[0]["servo_ok"]

    def take_goal(self, active):
        with try_lock(self.goal_lock) as acquired:
            if not acquired:
                return None  # 父进程持锁时跳过本次读取，不阻塞伺服。
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]
            if not slot["published_ns"] or (active is not None and active["command_id"] == slot["command_id"]):
                return None
            if not slot["taken_ns"]:
                slot["taken_ns"] = time.monotonic_ns()
            return slot.copy()

    def admit_servo(self, command_id):
        """与邮箱发布串行裁定本次准入。写入中或目标已换时跳过本步，锁不跨 SDK。"""
        with try_lock(self.goal_lock) as acquired:
            if acquired and np.frombuffer(self.goal, dtype=GOAL_DTYPE)[0]["command_id"] == command_id:
                return time.monotonic_ns()
        return None


class ArmStandstillTracker:
    def __init__(self, config: XArm7Config, *, target: np.ndarray | None = None):
        self.config = config
        self.target = target
        self.reset()

    def reset(self) -> None:
        self._previous_ns: int | None = None
        self._stable: tuple[np.ndarray, int] | None = None

    def stable_since(self, timestamp_ns: int) -> bool:
        return self._stable is not None and self._stable[1] <= timestamp_ns

    def observe(self, arm_state: np.ndarray, *, observed_ns: int, require_continuous: bool = False) -> bool:
        sample_ns = int(arm_state["timestamp_ns"][0])
        q, v = arm_state["qpos"][0], arm_state["qvel"][0]
        previous = self._previous_ns
        if previous is not None and not sample_is_fresh(previous, self.config.feedback_max_age_s, observed_ns):
            # 准备、回位和停机要求连续反馈。人工交接可从当前样本重新累计。
            self._stable = None
            if require_continuous:
                raise FeedbackUnavailable("arm feedback gap exceeded freshness budget")
        self._previous_ns = sample_ns
        valid = self.config.within_standstill_speed(v)
        if self.target is not None:
            valid = valid and np.max(np.abs(q - self.target)) <= HOME_POSITION_TOLERANCE_RAD
        if not valid:
            self._stable = None
            return False
        if self._stable is None or np.max(np.abs(q - self._stable[0])) > self.config.standstill_position_tolerance_rad:
            self._stable = q.copy(), observed_ns
        return sample_ns - self._stable[1] >= int(STANDSTILL_DWELL_S * 1e9)
