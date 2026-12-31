import time
from dataclasses import dataclass
import numpy as np
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.robots.xhand.feedback import CALIBRATION_FAILED, HAND_STATE_DTYPE, TACTILE_CHANNELS, valid_tactile_counts
from dexmani_real.utils import logger, positive_number, reject_if, require, sample_is_fresh

@dataclass(frozen=True)
class TactileCalibration:
    """偏置仅供本轮使用。valid_from_ns 是独立验证帧的单调时间。"""

    valid_from_ns: int
    bias_time_ns: int
    residual_max: dict[str, float]
    bias_sdk: dict[str, np.ndarray]

    @property
    def summary(self) -> dict:
        return {
            "valid_from_ns": self.valid_from_ns,
            "bias_time_ns": self.bias_time_ns,
            "residual_max": self.residual_max,
        }

    @property
    def metadata(self) -> dict:
        return dict(self.summary, bias_sdk={k: v.tolist() for k, v in self.bias_sdk.items()})

    @classmethod
    def from_metadata(cls, data, channels, *, contact_limits, residual_limits):
        bias, peaks = {}, {}
        for key in ("valid_from_ns", "bias_time_ns"):
            require(type(data[key]) is int and data[key] > 0, f"invalid tactile {key}")
        for name, contact, residual in zip(TACTILE_CHANNELS, contact_limits, residual_limits, strict=True):
            if name not in channels:
                continue
            contact = positive_number(f"{name} contact limit", contact)
            residual = positive_number(f"{name} residual limit", residual)
            peak = data["residual_max"][name]
            require(
                type(peak) in (int, float) and 0 <= peak <= residual,
                f"invalid {name} calibration residual",
            )

            # 无接触样本的均值仍须落在三轴计数范围及录制时的接触阈值内。
            values = np.asarray(data["bias_sdk"][name])
            shape = HAND_STATE_DTYPE[f"tactile_{name}"].shape
            require(values.shape == shape and values.dtype.kind in "fiu", f"invalid {name} bias")
            require(valid_tactile_counts(values).all(), f"{name} bias outside SDK range")
            require(
                np.linalg.norm(values, axis=-1).max() <= contact,
                f"{name} bias exceeds recorded contact limit",
            )
            bias[name], peaks[name] = values.astype(np.float32), peak
        return cls(data["valid_from_ns"], data["bias_time_ns"], peaks, bias)

    def force(self, channel, counts):
        # calc_force 标称 0.1 N/计数，raw_force 保留每个触点的局部计数。
        values = np.subtract(counts, self.bias_sdk[channel], dtype=np.float32)
        if channel == "aggregate":
            values *= 0.1
        return values

def calibrate_tactile(hand, *, cancel_requested) -> TactileCalibration | None:
    cfg, channels = hand.cfg, hand.io.tactile_channels
    require(channels, "no XHand tactile channels selected")
    timeout_ns = int(cfg.tactile_calibration_timeout_s * 1e9)
    contact_limits = dict(zip(TACTILE_CHANNELS, cfg.tactile_contact_limits, strict=True))
    residual_limits = dict(zip(TACTILE_CHANNELS, cfg.tactile_residual_limits, strict=True))

    def read_sample(deadline_ns):
        while time.monotonic_ns() < deadline_ns:
            reject_if(cancel_requested(), "XHand tactile calibration cancelled", OperationCancelled)
            summary_code = hand.get_state()
            hand.io.safety.require_ready()
            reject_if(cancel_requested(), "XHand tactile calibration cancelled", OperationCancelled)
            now_ns = time.monotonic_ns()
            if now_ns >= deadline_ns:
                break
            frame = hand.sample
            if summary_code == CALIBRATION_FAILED or CALIBRATION_FAILED in frame["tipboard_err"]:
                logger.warning("XHand 指尖传感器报告校准失败 (%d)", CALIBRATION_FAILED)
                return None

            # 部分更新也可暴露接触，但只有五指同步更新才能用于清零。
            sample_ns = int(frame["timestamp_ns"])
            complete = sample_is_fresh(sample_ns, cfg.tactile_max_age_s, now_ns)
            for name in channels:
                key = f"tactile_{name}"
                updated = frame[f"{key}_timestamp_ns"] == sample_ns
                counts = frame[key]
                if not updated.all():
                    complete = False
                    counts = counts[updated]

                if not valid_tactile_counts(counts).all():
                    logger.warning("XHand %s 触觉计数越界", name)
                    return None
                if (np.linalg.norm(counts, axis=-1) > contact_limits[name]).any():
                    logger.warning("XHand %s 触觉超过无接触阈值", name)
                    return None

            if complete:
                return frame
            time.sleep(cfg.tactile_calibration_interval_s)

        logger.warning("XHand 缺少五指同时有效的触觉样本")
        return None

    if read_sample(time.monotonic_ns() + timeout_ns) is None:
        return None
    # 传感器复位后，旧缓存不能参与新偏置的估计。
    for name in channels:
        hand.sample[f"tactile_{name}_timestamp_ns"] = 0
    hand.reset_tactile_sensors(cancel_requested)

    # SDK 复用当前帧，逐帧存入连续数组。最后一帧只参与验证。
    samples = np.empty(cfg.tactile_calibration_samples + 1, dtype=hand.sample.dtype)
    deadline_ns = time.monotonic_ns() + timeout_ns
    for i in range(len(samples)):
        time.sleep(cfg.tactile_calibration_interval_s)
        sample = read_sample(deadline_ns)
        if sample is None:
            return None
        samples[i] = sample

    bias, peaks = {}, {}
    for name in channels:
        values = samples[f"tactile_{name}"]
        bias[name] = values[:-1].mean(axis=0, dtype=np.float32)
        peaks[name] = float(np.linalg.norm(values - bias[name], axis=-1).max())
        if peaks[name] > residual_limits[name]:
            logger.warning("XHand %s 清零残差过大 %.2f", name, peaks[name])
            return None

    logger.info("XHand 触觉清零通过，最大残差 %s", peaks)
    return TactileCalibration(int(hand.sample["timestamp_ns"]), time.time_ns(), peaks, bias)
