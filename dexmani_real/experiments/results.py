"""控制提交时间、录制摘要与策略评测结果。"""

import logging
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import numpy as np

from dexmani_real.robot.commands import CommandSubmission
from dexmani_real.utils.io import write_json
from dexmani_real.utils.log import error_detail

logger = logging.getLogger(__name__)


class CommandTiming:
    """可选的提交时间表。只读已有回执，保留约两分钟的控制拍。"""

    def __init__(self, path: str | Path, *, mode: str, control_hz: float):
        self.path = Path(path).expanduser().absolute()
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        self.metadata = {"mode": mode, "clock": "monotonic_ns", "control_hz": float(control_hz)}
        self.samples: deque[dict] = deque(maxlen=ceil(120 * control_hz))
        self.count = 0
        self.failure: dict = {}

    def record(self, submission: CommandSubmission, *, raw_row: int | None = None) -> None:
        self.samples.append(
            {
                "attempt_ns": submission.attempt_ns,
                "arm_published_ns": submission.arm_published_ns,
                "hand_sdk_reply_ns": submission.action_timing[1] or None,
                "hold": submission.command.arm_hold,
                "raw_row": raw_row,
            }
        )
        self.count += 1

    def write(self) -> Path:
        control = {"samples": list(self.samples), "dropped": self.count - len(self.samples)}
        if self.failure:
            control["submission_failure"] = self.failure
        return write_json({"metadata": self.metadata, "control": control}, self.path, overwrite=False)


def format_recording_result(raw: dict | None) -> tuple[int, str]:
    """展示 Recorder 的观察结果；不判断设备停止或是否允许开始新段。"""
    if raw is None:
        return logging.INFO, "Raw：未启用或尚未开始录制。"
    status = raw["status"]
    failed = status == "failed" or raw["error"] is not None or raw["submission_persistence_error"] is not None
    warning = status == "pending" or raw["recording_truncated_reason"] is not None
    level = logging.ERROR if failed else logging.WARNING if warning else logging.INFO
    lines = [f"Raw：{status}，{raw['row_count']} 帧"]
    for key, label in (
        ("path", "路径"),
        ("staging_path", "暂存目录"),
        ("recording_truncated_reason", "录制截断"),
        ("error", "录制错误"),
        ("submission_failure_path", "提交故障"),
        ("submission_persistence_error", "故障写入失败"),
    ):
        if raw[key] is not None:
            lines.append(f"{label}：{raw[key]}")
    if any(raw["xhand_crc_counts"].values()):
        lines.append(f"XHand CRC: {raw['xhand_crc_counts']}")
    return level, "\n".join(lines)


def session_directory(root: Path) -> Path:
    base = root.expanduser().resolve()
    name = time.strftime("session_%Y%m%d_%H%M%S")
    suffix = 0
    while True:
        target = base / (f"{name}_{suffix:02d}" if suffix else name)
        try:
            target.mkdir(parents=True)
            return target
        except FileExistsError:
            suffix += 1


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RolloutResult:
    index: int
    started_utc: str | None = None
    duration_s: float = 0.0
    termination_reason: str | None = None
    termination_details: str | None = None
    errors: list[dict] = field(default_factory=list)
    raw: dict | None = None
    tactile_calibration: dict[str, bool | None] | None = None
    submission_failures: list[dict] = field(default_factory=list)
    skipped_slots: int = 0
    inference_ms: dict[str, int | float | None] = field(default_factory=dict)
    discard_requested: bool = False

    def summarize_inference(self, durations_ns: list[int]) -> None:
        # 关闭超时后模型线程仍可能追加耗时，计数与分位数使用同一份快照。
        values = np.asarray(durations_ns, dtype=np.float64) / 1e6
        keys = ("p50", "p95", "p99", "max")
        stats = np.percentile(values, [50, 95, 99, 100]).tolist() if values.size else [None] * len(keys)
        self.inference_ms = {"count": len(values), **dict(zip(keys, stats, strict=True))}

    def log(self) -> None:
        logger.info(
            f"第 {self.index:03d} 段控制结束，时长 {self.duration_s:.1f} s，跳过 {self.skipped_slots} 拍\n"
            f"结束原因 {self.termination_reason}，详情 {self.termination_details}\n推理耗时 (ms) {self.inference_ms}"
        )
        level, text = format_recording_result(self.raw)
        logger.log(level, "%s", text)


@dataclass
class SessionResult:
    started_utc: str = field(default_factory=utc_now)
    ended_utc: str | None = None
    termination_reason: str | None = None
    errors: list[dict[str, str]] = field(default_factory=list)
    episodes: list[RolloutResult] = field(default_factory=list)

    def finish(self, errors, *, estop: bool, startup_cancelled: bool) -> None:
        self.ended_utc = self.ended_utc or utc_now()
        self.errors = [error_detail(stage, exc) for stage, exc in errors]
        if estop:
            self.termination_reason = "estop"
        elif errors or any(result.errors for result in self.episodes):
            self.termination_reason = "failed"
        else:
            self.termination_reason = "startup_cancelled" if startup_cancelled else "quit"

    def save(self, directory: Path | None, *, estop: bool) -> None:
        if directory is not None:
            payload = {**asdict(self), "emergency_stop_requested": estop}
            write_json(payload, directory / "session_result.json")
