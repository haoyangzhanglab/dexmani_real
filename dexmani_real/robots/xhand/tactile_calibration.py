"""五指无接触校准。只在独立查询验证通过后，才将拟合偏置用于在线反馈。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.robots import commands
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils.timing import sample_is_fresh

if TYPE_CHECKING:
    from dexmani_real.robots.xhand.xhand import XHand

logger = logging.getLogger(__name__)


@dataclass
class TactileCalibration:
    """最近的复校结果和当前偏置是否生效可不同，比如复位前检测到接触。"""

    reset: dict[str, object] = field(default_factory=dict)
    bias: dict[str, np.ndarray] | None = None
    bias_time_ns: int | None = None
    bias_applied: bool = False
    issue: str | None = "not calibrated"

    @property
    def active_bias(self) -> dict[str, np.ndarray] | None:
        return self.bias if self.bias_applied else None

    def begin_reset(self, results: dict[int, int]) -> None:
        # 首个请求就可能改变硬件零点。即使回执丢失，旧偏置也只能用于追溯。
        self.bias_applied = False
        self.issue = "SDK reset without verified calibration"
        self.reset = {"hand_tactile_reset_time_ns": time.time_ns(), "hand_tactile_reset_result": results}

    def fail(self, issue: str) -> bool:
        self.issue = issue
        logger.warning("XHand tactile calibration unsuccessful: %s", issue)
        return False

    @property
    def metadata(self) -> dict[str, dict]:
        return {
            "tactile_reset": self.reset,
            "tactile_calibration": {
                "calibrated": self.issue is None,
                "issue": self.issue,
                "bias_applied": self.bias_applied,
                "bias_time_ns": self.bias_time_ns,
                "bias_sdk": {name: values.tolist() for name, values in self.bias.items()} if self.bias else None,
            },
        }


def unconfirmed_calibration(previous: dict[str, dict]) -> dict[str, dict]:
    """父进程未收到回执，无法推断设备进程是否已经复位。"""
    return {
        "tactile_reset": {"issue": "XHand tactile reset outcome unknown"},
        "tactile_calibration": {
            **previous["tactile_calibration"],
            "calibrated": False,
            "bias_applied": None,
            "issue": "XHand calibrate acknowledgement missing",
        },
    }


def calibrate_tactile(hand: XHand, *, cancel_requested) -> bool:
    """操作者确认无接触后检查当前偏置、复位五指并用原始 SDK 样本重新估计偏置。"""
    cfg, state = hand.cfg, hand.calibration
    state.issue = "calibration incomplete"
    if hand.command is None:
        raise commands.RobotError("XHand is not connected")
    timeout_ns = int(cfg.tactile_calibration_timeout_s * 1e9)
    baseline = _read_sample(hand, time.monotonic_ns() + timeout_ns, cancel_requested)
    if baseline is None:
        return state.fail("missing fresh pre-reset tactile feedback")
    if not _within_limits(baseline, cfg.tactile_contact_limits):
        return state.fail("pre-reset contact limit exceeded")

    results = hand.reset_tactile_sensors(cancel_requested)
    if any(results.values()):
        return state.fail("one or more sensor resets unconfirmed")

    deadline_ns = time.monotonic_ns() + timeout_ns
    samples = []
    # 最后一次主动查询只参与残差检验，不能让验证帧影响估计值。
    for _ in range(cfg.tactile_calibration_samples + 1):
        time.sleep(cfg.tactile_calibration_interval_ns / 1e9)
        sample = _read_sample(hand, deadline_ns, cancel_requested)
        if sample is None:
            return state.fail("insufficient fresh calibration or verification samples")
        if not _within_limits(sample, cfg.tactile_contact_limits):
            return state.fail("post-reset contact limit exceeded")
        samples.append(sample)

    channels = [np.stack(values) for values in zip(*samples, strict=True)]
    bias = tuple(x[:-1].mean(axis=0, dtype=np.float64).astype(np.float32) for x in channels)
    residuals = (x - offset for x, offset in zip(channels, bias, strict=True))
    if not _within_limits(residuals, cfg.tactile_residual_limits):
        return state.fail("calibration residual limit exceeded")
    state.bias = dict(zip(TACTILE_CHANNELS, bias, strict=True))
    state.bias_time_ns = time.time_ns()
    state.bias_applied = True
    state.issue = None
    logger.info("XHand tactile calibration accepted (%d fit samples)", len(samples) - 1)
    return True


def _within_limits(channels, limits) -> bool:
    return all(np.max(np.linalg.norm(values, axis=-1)) <= limit for values, limit in zip(channels, limits, strict=True))


def _read_sample(hand: XHand, deadline_ns: int, cancel_requested) -> tuple[np.ndarray, ...] | None:
    """每帧必须同时包含五指的合力与分布力，不能从后台逐指缓存拼出校准样本。"""

    def check_cancelled():
        if hand.io.safety.overcurrent_ns.value:
            raise commands.HandOvercurrent("hand_overcurrent")
        if cancel_requested():
            raise commands.OperationCancelled("XHand tactile calibration cancelled")

    while time.monotonic_ns() < deadline_ns:
        check_cancelled()
        state = hand.get_state(deadline_ns=deadline_ns, tactile_channels=TACTILE_CHANNELS)
        check_cancelled()
        now_ns = time.monotonic_ns()
        if now_ns >= deadline_ns:
            break
        if state is not None and sample_is_fresh(state.timestamp_ns, hand.cfg.tactile_max_age_s, now_ns):
            tactile = state.tactile
            if all(tactile[name].valid.all() for name in TACTILE_CHANNELS):
                return tuple(tactile[name].values for name in TACTILE_CHANNELS)
        time.sleep(min(hand.cfg.tactile_calibration_interval_ns, deadline_ns - now_ns) / 1e9)
    return None
