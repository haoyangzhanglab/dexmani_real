"""策略评测结果与会话归档。"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dexmani_real.utils.io import write_json
from dexmani_real.utils.log import error_detail

logger = logging.getLogger(__name__)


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
    discarded_prediction_error: dict | None = None
    prediction_stall: dict | None = None
    warning_summary: dict | None = None
    hand_hold: dict | None = None
    raw: dict | None = None
    tactile_calibration: dict[str, bool | None] | None = None
    submission_failures: list[dict] = field(default_factory=list)
    policy_submissions: int = 0
    expert_submissions: int = 0
    assisted: bool | None = False
    discard_requested: bool = False

    def record_failures(self, failures):
        """人工目标已发布即算辅助。无法判断是否发布时，留待人工复核。"""
        self.assisted = self.expert_submissions > 0
        archived = self.raw and (self.raw.get("path") or self.raw.get("submission_failure_path"))
        for event in failures:
            if event["source"] == "expert" and not self.assisted:
                if event["arm_published_ns"] is not None:
                    self.assisted = True
                elif event["outcome"] == "submission_unknown":
                    self.assisted = None
        self.submission_failures = (
            [{k: event[k] for k in ("source", "outcome")} for event in failures] if archived else failures
        )

    def log(self) -> None:
        logger.info(
            "第 %03d 轮 %s（%s），%.1f s，策略 %d 步，人工 %d 步",
            self.index,
            self.termination_reason,
            self.termination_details,
            self.duration_s,
            self.policy_submissions,
            self.expert_submissions,
        )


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
        elif errors or any(
            result.errors or result.discarded_prediction_error or result.prediction_stall for result in self.episodes
        ):
            self.termination_reason = "failed"
        else:
            self.termination_reason = "startup_cancelled" if startup_cancelled else "quit"

    def save(self, directory: Path | None, *, estop: bool) -> None:
        if directory is not None:
            payload = {**asdict(self), "emergency_stop_requested": estop}
            write_json(payload, directory / "session_result.json")
