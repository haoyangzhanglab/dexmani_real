"""实验连接前的设备配置和命令频率检查。"""

from dexmani_real.config.real import RealConfig
from dexmani_real.robot.model import (
    XHAND_RATED_QPOS_MAX_RAD,
    XHAND_RATED_QPOS_MIN_RAD,
    validate_hand_target,
)


def validate_robot_config(cfg: RealConfig) -> None:
    """连接前校验臂手配置及反馈周期，不读取设备或标定。"""
    cfg.arm.validate()
    if cfg.hand.enabled:
        cfg.hand.validate()
        cfg.hand.validate_home()
    else:
        # 禁用手部通信时，组合碰撞模型仍使用固定的手部 HOME 姿态。
        validate_hand_target(cfg.hand.home_qpos_rad, XHAND_RATED_QPOS_MIN_RAD, XHAND_RATED_QPOS_MAX_RAD)
    for box in cfg.environment.static_boxes:
        box.validate()


def validate_xhand_target_rate(control_hz: float) -> None:
    if control_hz > 83:
        raise ValueError("XHand targets exceed the documented 83 Hz upper bound")
