"""遥操作与回放的主机事件记录及设备时序缓冲。"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from collections import deque
from math import ceil, radians
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np

from dexmani_real.config.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.ipc.ring import SharedRing
from dexmani_real.robot.model import ARM_JOINT_SHAPE
from dexmani_real.utils.io import publish, write_json

TRACE_WINDOW_S = 120

SERVO_DTYPE = np.dtype([
    ("scheduled_ns", "<i8"),
    ("sdk_started_ns", "<i8"),
    ("sdk_finished_ns", "<i8"),
    ("goal_published_ns", "<i8"),
    ("qpos", "<f8", ARM_JOINT_SHAPE),
    ("succeeded", "?"),
])
FEEDBACK_DTYPE = np.dtype([
    ("started_ns", "<i8"),
    ("finished_ns", "<i8"),
    ("qpos", "<f8", ARM_JOINT_SHAPE),
    ("qvel", "<f8", ARM_JOINT_SHAPE),
    ("succeeded", "?"),
])


def copy_samples(ring: SharedRing) -> dict:
    """读取收尾时仍保留的样本，跳过未写完或已被覆盖的槽。"""
    last = ring.latest_sequence
    first = max(1, last - ring.capacity + 1)
    slots = ring.slots
    names = cast(tuple[str, ...], ring.dtype.names)
    samples = []
    for sequence in range(first, last + 1):
        slot = slots[sequence % ring.capacity]
        marker = sequence * 2
        if int(slot["sequence"]) != marker:
            continue
        sample = slot["data"].copy()
        if int(slot["sequence"]) == marker:
            samples.append({name: sample[name].tolist() for name in names})
    return {"dropped": last - len(samples), "samples": samples}


class ArmTiming:
    """xarm-owner 独占写入的两路诊断缓冲区。"""

    def __init__(self, ctx, arm):
        self.servo = SharedRing(ctx, SERVO_DTYPE, ceil(TRACE_WINDOW_S * arm.servo_hz))
        self.feedback = SharedRing(ctx, FEEDBACK_DTYPE, ceil(TRACE_WINDOW_S * arm.feedback_hz))

    def record_servo(self, *, scheduled_ns, sdk_started_ns, sdk_finished_ns, goal_published_ns, qpos, succeeded):
        self.servo.write(
            scheduled_ns=scheduled_ns, sdk_started_ns=sdk_started_ns, sdk_finished_ns=sdk_finished_ns,
            goal_published_ns=goal_published_ns, qpos=qpos, succeeded=succeeded,
        )

    def record_feedback(self, *, started_ns, finished_ns, qpos, qvel, succeeded):
        self.feedback.write(
            started_ns=started_ns, finished_ns=finished_ns,
            qpos=qpos if succeeded else 0.0, qvel=qvel if succeeded else 0.0, succeeded=succeeded,
        )


class TeleopTiming:
    def __init__(self, path, *, mode, control_hz, arm, motion):
        self.path = Path(path).expanduser().absolute()
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        ctx = mp.get_context("spawn")
        self.arm = ArmTiming(ctx, arm)
        self.hand_feedback = SharedRing(ctx, [
            ("timestamp_ns", "<i8"), ("finished_ns", "<i8"), ("feedback_timestamp_ns", "<i8"), ("succeeded", "?"),
        ], ceil(TRACE_WINDOW_S * 1e9 / FEEDBACK_PERIOD_NS))
        self.metadata = {
            "mode": mode,
            "clock": "monotonic_ns",
            "control_hz": float(control_hz),
            "servo_hz": float(arm.servo_hz),
            "feedback_hz": float(arm.feedback_hz),
            "feedback_max_age_s": float(arm.feedback_max_age_s),
            "ik_speed_rad_s": min(radians(motion.ik_target_speed_deg_s), arm.max_joint_velocity_rad_per_s),
            "joint_limit_lower_rad": np.asarray(arm.joint_limit_lower).tolist(),
            "joint_limit_upper_rad": np.asarray(arm.joint_limit_upper).tolist(),
        }
        # 一次控制步可能包含输入、求解、臂手 I/O 等多条事件。
        self.events: deque[dict] = deque(maxlen=ceil(TRACE_WINDOW_S * control_hz * 8))
        self.dropped = 0
        self.lock = threading.Lock()

    def add(self, event, *, timestamp_ns=None, **fields):
        row = {
            "event": event,
            "timestamp_ns": int(timestamp_ns) if timestamp_ns is not None else time.monotonic_ns(),
            **{
                name: value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
                for name, value in fields.items()
            },
        }
        with self.lock:
            if len(self.events) == self.events.maxlen:
                self.dropped += 1
            self.events.append(row)

    def write(self) -> Path:
        with self.lock:
            control_samples = list(self.events)
            control_dropped = self.dropped
        payload = {
            "metadata": self.metadata,
            "control": {"dropped": control_dropped, "samples": control_samples},
            "servo": copy_samples(self.arm.servo),
            "feedback": copy_samples(self.arm.feedback),
            "hand_feedback": copy_samples(self.hand_feedback),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent, prefix=".teleop-timing-") as directory:
            temporary = write_json(payload, Path(directory) / "timing.json")
            return publish(temporary, self.path)
