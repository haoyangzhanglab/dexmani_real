import time
from dataclasses import dataclass, field
import numpy as np
from dexmani_real.robots.errors import OperationCancelled, RobotError
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils import logger, reject_if, sample_is_fresh

@dataclass
class TactileCalibration:
    """最近的复校结果和当前偏置是否生效可不同，比如复位前检测到接触。"""

    reset: dict[str, object] = field(default_factory=dict)
    bias: dict[str, np.ndarray] | None = None
    bias_time_ns: int | None = None
    bias_applied: bool = False
    issue: str | None = "not calibrated"

    def begin_reset(self, results: dict[int, int]) -> None:
        # 即使回执丢失，设备也可能已经调零，旧偏置只能用于追溯。
        self.bias_applied, self.issue = False, "SDK reset without verified calibration"
        self.reset = {
            "hand_tactile_reset_time_ns": time.time_ns(),
            "hand_tactile_reset_result": results,
        }

    def fail(self, issue: str) -> None:
        self.issue = issue
        logger.warning("XHand tactile calibration unsuccessful: %s", issue)

    @property
    def metadata(self) -> dict[str, dict]:
        bias = {name: values.tolist() for name, values in self.bias.items()} if self.bias else None
        status = {
            "calibrated": self.issue is None,
            "issue": self.issue,
            "bias_applied": self.bias_applied,
            "bias_time_ns": self.bias_time_ns,
            "bias_sdk": bias,
        }
        return {"tactile_reset": self.reset, "tactile_calibration": status}

def unconfirmed_calibration(previous):
    # 父进程未收到回执，无法推断设备进程是否已经复位。
    reset = {"issue": "XHand tactile reset outcome unknown"}
    unknown = {"calibrated": False, "bias_applied": None, "issue": "XHand calibrate acknowledgement missing"}
    return {"tactile_reset": reset, "tactile_calibration": previous["tactile_calibration"] | unknown}

def tactile_calibration_flags(parameters: dict) -> dict[str, bool | None]:
    """复校回执丢失时，bias_applied 为 None。"""
    return {key: parameters["tactile_calibration"][key] for key in ("calibrated", "bias_applied")}

def calibrate_tactile(hand, *, cancel_requested) -> None:
    cfg, state = hand.cfg, hand.calibration
    state.issue = "calibration incomplete"
    reject_if(hand.command is None, "XHand is not connected", RobotError)
    timeout_ns = int(cfg.tactile_calibration_timeout_s * 1e9)

    # 操作者确认无接触后仍需复查，避免把接触力计入零偏。
    pre_reset = _read_sample(hand, time.monotonic_ns() + timeout_ns, cancel_requested)
    if pre_reset is None:
        return state.fail("missing fresh pre-reset tactile feedback")
    if not _within_limits(pre_reset, cfg.tactile_contact_limits):
        return state.fail("pre-reset contact limit exceeded")
    if any(hand.reset_tactile_sensors(cancel_requested).values()):
        return state.fail("one or more sensor resets unconfirmed")

    deadline_ns = time.monotonic_ns() + timeout_ns
    samples = []
    for _ in range(cfg.tactile_calibration_samples + 1):
        time.sleep(cfg.tactile_calibration_interval_s)
        sample = _read_sample(hand, deadline_ns, cancel_requested)
        if sample is None:
            return state.fail("insufficient fresh calibration or verification samples")
        if not _within_limits(sample, cfg.tactile_contact_limits):
            return state.fail("post-reset contact limit exceeded")
        samples.append(sample)

    # 最后一帧只检验残差，避免验证样本影响偏置估计。
    by_channel = [np.stack(values) for values in zip(*samples, strict=True)]
    bias = tuple(values[:-1].mean(axis=0, dtype=np.float64).astype(np.float32) for values in by_channel)

    residuals = (values - offset for values, offset in zip(by_channel, bias, strict=True))
    if not _within_limits(residuals, cfg.tactile_residual_limits):
        return state.fail("calibration residual limit exceeded")

    state.bias, state.bias_time_ns = dict(zip(TACTILE_CHANNELS, bias, strict=True)), time.time_ns()
    state.bias_applied, state.issue = True, None
    logger.info("XHand tactile calibration accepted (%d fit samples)", len(samples) - 1)

def _within_limits(channels, limits) -> bool:
    return all(
        np.max(np.linalg.norm(values, axis=-1)) <= limit
        for values, limit in zip(channels, limits, strict=True)
    )

def _read_sample(hand, deadline_ns: int, cancel_requested) -> tuple[np.ndarray, ...] | None:
    """每帧必须同时包含五指的合力与分布力，不能从后台逐指缓存拼出校准样本。"""
    def check_cancelled():
        hand.io.safety.require_ready()
        reject_if(cancel_requested(), "XHand tactile calibration cancelled", OperationCancelled)

    while time.monotonic_ns() < deadline_ns:
        check_cancelled()
        state = hand.get_state(deadline_ns=deadline_ns, tactile_channels=TACTILE_CHANNELS)
        check_cancelled()

        now_ns = time.monotonic_ns()
        if now_ns >= deadline_ns:
            break
        if sample_is_fresh(state.timestamp_ns, hand.cfg.tactile_max_age_s, now_ns):
            tactile = state.tactile
            if all(tactile[name].valid.all() for name in TACTILE_CHANNELS):
                return tuple(tactile[name].values for name in TACTILE_CHANNELS)

        time.sleep(min(hand.cfg.tactile_calibration_interval_s, (deadline_ns - now_ns) / 1e9))
    return None
