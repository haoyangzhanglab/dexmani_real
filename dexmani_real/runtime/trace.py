"""遥操作与回放的主机事件记录及设备时序缓冲。"""

import threading
import time
from collections import deque
from math import ceil, radians
from pathlib import Path
from typing import cast

import numpy as np

from dexmani_real.config.xhand import FEEDBACK_PERIOD_NS
from dexmani_real.geometry.robot_model import ARM_JOINT_SHAPE
from dexmani_real.utils.io import write_json
from dexmani_real.utils.ipc import SharedRing

TRACE_WINDOW_S = 120

SERVO_DTYPE = np.dtype(
    [
        ("scheduled_ns", "<i8"),
        ("sdk_started_ns", "<i8"),
        ("sdk_finished_ns", "<i8"),
        ("goal_published_ns", "<i8"),
        ("qpos", "<f8", ARM_JOINT_SHAPE),
        ("succeeded", "?"),
    ]
)
FEEDBACK_DTYPE = np.dtype(
    [
        ("started_ns", "<i8"),
        ("finished_ns", "<i8"),
        ("qpos", "<f8", ARM_JOINT_SHAPE),
        ("qvel", "<f8", ARM_JOINT_SHAPE),
        ("succeeded", "?"),
    ]
)


def copy_samples(ring: SharedRing) -> dict:
    rows, dropped = ring.copy_window()
    names = cast(tuple[str, ...], rows.dtype.names)
    columns = [rows[name].tolist() for name in names]
    samples = [dict(zip(names, row, strict=True)) for row in zip(*columns, strict=True)]
    return {"dropped": dropped, "samples": samples}


class ArmTrace:
    """xarm-owner 独占写入的两路诊断缓冲区。"""

    def __init__(self, arm):
        self.servo = SharedRing(SERVO_DTYPE, ceil(TRACE_WINDOW_S * arm.servo_hz))
        self.feedback = SharedRing(FEEDBACK_DTYPE, ceil(TRACE_WINDOW_S * arm.feedback_hz))


class ControlTrace:
    def __init__(self, path, *, mode, control_hz, arm, motion):
        self.path = Path(path).expanduser().absolute()
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        self.arm = ArmTrace(arm)
        self.hand_feedback = SharedRing(
            [("timestamp_ns", "<i8"), ("finished_ns", "<i8"), ("feedback_timestamp_ns", "<i8"), ("succeeded", "?")],
            ceil(TRACE_WINDOW_S * 1e9 / FEEDBACK_PERIOD_NS),
        )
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

    def record_ik(self, pose, step, result, *, started_ns, control_ns):
        self.add(
            "ik",
            timestamp_ns=started_ns,
            finished_ns=time.monotonic_ns(),
            control_ns=control_ns,
            desired_position_m=pose.p,
            desired_quat_wxyz=pose.q,
            h_s=step.dt_s,
            reference_qpos=step.command,
            measured_qpos=step.measured,
            goal_qpos=result.qpos,
            rejection_reason=result.reason,
            ik_diagnostics=result.diagnostics,
        )

    def record_vr_tick(self, row, planned_ns: int, issues: list[str]) -> None:
        vr = row.vr or {}
        self.add(
            "control_tick",
            timestamp_ns=row.control_timestamp_ns,
            scheduled_ns=planned_ns,
            observation_ns=row.observation_timestamp_ns,
            arm_feedback_ns=row.arm["timestamp_ns"][0],
            wrist_recv_ns=vr.get("wrist_recv_ts_ns"),
            vr_recv_ns=vr.get("recv_ts_ns"),
            vr_sequence_id=vr.get("sequence_id"),
            wrist_sequence_id=vr.get("wrist_sequence_id"),
            wrist_pos_m=vr.get("wrist_pos"),
            wrist_quat_wxyz=vr.get("wrist_quat_wxyz"),
            rejection_reason=", ".join(issues) if issues else None,
        )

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
        return write_json(payload, self.path, overwrite=False)
