"""录制摘要与策略评测结果。"""

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from dexmani_real.utils.io import write_json
from dexmani_real.utils.log import error_detail

logger = logging.getLogger(__name__)


def format_recording_result(raw: dict | None) -> tuple[int, str]:
    """展示 Recorder 的观察结果；不判断设备停止或是否允许开始新段。"""
    if raw is None:
        return logging.INFO, "Raw：未启用或尚未开始录制。"
    status = raw["status"]
    failed = status == "failed" or raw["error"] is not None or raw["submission_persistence_error"] is not None
    warning = status == "pending" or raw["recording_truncated_reason"] is not None
    level = logging.ERROR if failed else logging.WARNING if warning else logging.INFO
    lines = [f"Raw：{status}，{raw['row_count']} 帧"]
    if lengths := raw.get("segment_lengths"):
        lines.append(f"连续段长度（帧）：{lengths}")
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
    prediction_wait_slots: int = 0
    prediction_requests: int = 0
    discarded_predictions: int = 0
    expired_predictions: int = 0
    policy_selections: int = 0
    policy_submissions: int = 0
    hold_s: float = 0.0
    takeover_requests: int = 0
    expert_entries: int = 0
    expert_submissions: int = 0
    vr_rejections: int = 0
    vr_reanchors: int = 0
    policy_returns: int = 0
    inference_ms: dict[str, int | float | None] = field(default_factory=dict)
    observation_to_submission_ms: dict[str, float | None] = field(default_factory=dict)
    discard_requested: bool = False

    def summarize_timing(self, durations_ns: list[int], ages_ns: list[int]) -> None:
        # 关闭超时后模型线程仍可能追加耗时，计数与分位数使用同一份快照。
        values = np.asarray(durations_ns, dtype=np.float64) / 1e6
        keys = ("p50", "p95", "p99", "max")
        stats = np.percentile(values, [50, 95, 99, 100]).tolist() if values.size else [None] * len(keys)
        self.inference_ms = {"count": len(values), **dict(zip(keys, stats, strict=True))}

        ages = np.asarray(ages_ns, dtype=np.float64) / 1e6
        p50, p95 = np.percentile(ages, [50, 95]).tolist() if ages.size else (None, None)
        self.observation_to_submission_ms = {"p50": p50, "p95": p95}

    def log(self) -> None:
        logger.info(
            f"第 {self.index:03d} 段控制结束，时长 {self.duration_s:.1f} s，跳过 {self.skipped_slots} 拍\n"
            f"策略请求 {self.prediction_requests}，选中 {self.policy_selections}，提交 {self.policy_submissions}，"
            f"等待预测 {self.prediction_wait_slots} 拍，失效回收 {self.discarded_predictions}，超时完成 {self.expired_predictions}\n"
            f"保持 {self.hold_s:.2f} s，观测组装至提交 (ms) {self.observation_to_submission_ms}\n"
            f"结束原因 {self.termination_reason}，详情 {self.termination_details}\n推理耗时 (ms) {self.inference_ms}"
        )
        if self.takeover_requests:
            logger.info(
                f"接管请求 {self.takeover_requests} 次，进入人工控制 {self.expert_entries} 次，"
                f"人工提交 {self.expert_submissions}，交还策略 {self.policy_returns} 次，"
                f"VR 拒解 {self.vr_rejections} 次，重新锚定 {self.vr_reanchors} 次"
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
