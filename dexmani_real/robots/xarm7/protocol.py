"""臂手联合目标须等上一目标的首次伺服成功回执。制动可立即覆盖，伺服不等待发布者。"""

import time
from dataclasses import dataclass

import numpy as np

from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE
from dexmani_real.robots import commands
from dexmani_real.utils import fields, reject_if, require, sample_is_fresh
from dexmani_real.utils.shared_memory import SPAWN, SharedMemoryRingBuffer, try_lock

# startup 和 prepare 的基础等待预算。
READY_TIMEOUT_S = 15.0
EXECUTOR_TIMEOUT_S = 3.0
STANDSTILL_DWELL_S = 0.30
ARM_HOME_TIMEOUT_S = 60.0
HOME_POSITION_TOLERANCE_RAD = 0.02

ARM_STATE_DTYPE = np.dtype(
    [("qpos", "<f8", ARM_JOINT_SHAPE), ("qvel", "<f8", ARM_JOINT_SHAPE), ("timestamp_ns", "<u8")]
)

GOAL_DTYPE = np.dtype(
    fields("command_id published_ns taken_ns", "i8")
    + [("hold", "?"), ("expires_ns", "i8"), ("q_goal", "f8", ARM_JOINT_SHAPE)]
)


@dataclass(frozen=True)
class ArmRequest:
    deadline_ns: int
    samples: np.ndarray | None = None  # 仅 HOME 携带轨迹。
    hand_max_age_s: float | None = None


class ArmChannels:
    def __init__(self, *, stop_signal, emergency_signal):
        self.stop, self.emergency = stop_signal, emergency_signal
        self.closing, self.sdk_stop_handled, self.ready = (SPAWN.Event() for _ in range(3))
        self.device_claimed = SPAWN.Event()  # Owner 已取得排他锁并进入 SDK 启动。
        self.fault, self.stop_error, self.disconnect_error = (SPAWN.RawArray("c", 1024) for _ in range(3))
        self.stop_observed_ns = SPAWN.RawValue("q", 0)
        # 仅 Owner 写；先写原因再置 stop，接纳新操作时清除。
        self.stop_reason = SPAWN.RawArray("c", 64)
        self.home_hand_stamp = SPAWN.RawValue("q", 0)  # 同反馈环，x86_64 单写对齐时间戳。
        self.goal_lock, self.goal = SPAWN.Lock(), SPAWN.RawArray("b", GOAL_DTYPE.itemsize)
        self.feedback = SharedMemoryRingBuffer(ARM_STATE_DTYPE)
        self.results = SharedMemoryRingBuffer([("command_id", "i8"), *commands.ARM_RECEIPT_FIELDS])

    def standstill_confirmed(self, cfg):
        stopped = self.stop.is_set() and self.sdk_stop_handled.is_set() and not self.stop_error.value
        return stopped and sample_is_fresh(self.stop_observed_ns.value, cfg.feedback_max_age_s, time.monotonic_ns())

    def publish_goal(self, command, *, command_id, expires_ns, publish_by_ns):
        publish_by_ns = min(publish_by_ns, expires_ns)
        with try_lock(self.goal_lock, max(0, publish_by_ns - time.monotonic_ns()) / 1e9) as acquired:
            require(acquired, "arm target publication expired waiting for mailbox", commands.CommandExpired)
            slot = np.frombuffer(self.goal, dtype=GOAL_DTYPE, count=1)
            previous = slot[0].copy()
            joint = command.hand_qpos is not None
            if joint and previous["published_ns"] and not self.servo_accepted(previous["command_id"]):
                raise commands.OperationCancelled("previous arm target has no successful servo reply")
            # 即使 Owner 已取走旧目标，也不能越过它的有效期续租。
            if previous["expires_ns"]:
                publish_by_ns = min(publish_by_ns, int(previous["expires_ns"]))
            # 持锁时新值对 Owner 不可见。写完才判定提交，失败时恢复原槽。
            try:
                qpos = command.arm_qpos if command.arm_qpos is not None else 0.0
                slot[0] = (command_id, 0, 0, command.arm_hold, expires_ns, qpos)
                if self.closing.is_set() or self.stop.is_set() or self.emergency.is_set():
                    raise commands.OperationCancelled("arm target run cancelled")
                published_ns = time.monotonic_ns()
                reject_if(published_ns >= publish_by_ns, "arm target deadline expired", commands.CommandExpired)
                slot[0]["published_ns"] = published_ns
                return published_ns
            except BaseException:
                slot[0] = previous
                raise

    def clear_goal(self, *, deadline_ns):
        """调用方已停止旧发布者；停止态持锁完成清空，不执行 SDK。"""
        with try_lock(self.goal_lock, max(0, deadline_ns - time.monotonic_ns()) / 1e9) as acquired:
            require(acquired, "arm mailbox clear timed out", TimeoutError)
            np.frombuffer(self.goal, dtype=GOAL_DTYPE).fill(0)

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
        self.config, self.target = config, target
        self.reset()

    def reset(self) -> None:
        self._previous_ns: int | None = None
        self._stable: tuple[np.ndarray, int] | None = None

    def stable_since(self, timestamp_ns: int) -> bool:
        return self._stable is not None and self._stable[1] <= timestamp_ns

    def observe(self, sample: np.void, *, observed_ns: int, require_continuous: bool = False) -> bool:
        sample_ns = int(sample["timestamp_ns"])
        q, v = sample["qpos"], sample["qvel"]
        previous = self._previous_ns
        if previous is not None and not sample_is_fresh(previous, self.config.feedback_max_age_s, observed_ns):
            # 阻塞等待时断流即失败。持续监听时重置停稳窗口。
            self._stable = None
            reject_if(require_continuous, "arm feedback gap exceeded freshness budget", commands.FeedbackUnavailable)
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
