"""策略评测结果与会话归档。"""

import logging
import time
from collections import Counter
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
    raw: dict | None = None
    tactile_calibration: dict[str, bool | None] | None = None
    submission_failures: list[dict] = field(default_factory=list)
    skipped_slots: int = 0
    handoff_misses: int = 0
    prediction_expirations: int = 0
    insufficient_budget_slots: int = 0
    policy_submissions: int = 0
    takeover_requests: int = 0
    expert_entries: int = 0
    expert_submissions: int = 0
    policy_returns: int = 0
    trace_path: str | None = None
    discard_requested: bool = False

    def log(self) -> None:
        logger.info(
            "第 %03d 轮 %s（%s），%.1f s，策略 %d 步，人工 %d 步，跳拍 %d，错过交接 %d，预测过期 %d，余量不足 %d",
            self.index,
            self.termination_reason,
            self.termination_details,
            self.duration_s,
            self.policy_submissions,
            self.expert_submissions,
            self.skipped_slots,
            self.handoff_misses,
            self.prediction_expirations,
            self.insufficient_budget_slots,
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
        elif errors or any(result.errors for result in self.episodes):
            self.termination_reason = "failed"
        else:
            self.termination_reason = "startup_cancelled" if startup_cancelled else "quit"

    def save(self, directory: Path | None, *, estop: bool) -> None:
        if directory is not None:
            counts = {
                "attempts": len(self.episodes),
                "started": sum(e.started_utc is not None for e in self.episodes),
                "with_expert": sum(e.expert_submissions > 0 for e in self.episodes),
                "with_submission_failure": sum(bool(e.submission_failures) for e in self.episodes),
                "by_termination": dict(Counter(e.termination_reason for e in self.episodes)),
            }
            payload = {**asdict(self), "counts": counts, "emergency_stop_requested": estop}
            write_json(payload, directory / "session_result.json")
