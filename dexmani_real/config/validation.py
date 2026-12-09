"""实验连接前的设备配置和命令频率检查。"""

from dexmani_real.config.real import RealConfig


def validate_robot_config(cfg: RealConfig) -> None:
    """连接前校验臂手配置及反馈周期，不读取设备或标定。"""
    cfg.arm.validate()
    cfg.hand.validate()
    for box in cfg.environment.static_boxes:
        box.validate()


def validate_xhand_target_rate(control_hz: float) -> None:
    if control_hz > 83:
        raise ValueError("XHand targets exceed the documented 83 Hz upper bound")
