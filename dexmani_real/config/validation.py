"""实验连接前的设备配置和命令频率检查。"""

from dexmani_real.config.real import RealConfig
from dexmani_real.config.xhand import FEEDBACK_HZ, FEEDBACK_PERIOD_NS


def validate_robot_config(cfg: RealConfig) -> None:
    """连接前校验臂手配置及反馈周期，不读取设备或标定。"""
    cfg.arm.validate()
    if cfg.hand.enabled:
        cfg.hand.validate()
        if FEEDBACK_PERIOD_NS >= int(cfg.hand.feedback_max_age_s * 1e9):
            raise ValueError(f"{FEEDBACK_HZ} Hz feedback service must fit hand.feedback_max_age_s")


def validate_xhand_target_rate(control_hz: float) -> None:
    if control_hz > 83:
        raise ValueError("XHand targets exceed the documented 83 Hz upper bound")
