"""空闲态操作键共用的 HOME 与触觉校准。"""

import logging

from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HomeTimeout,
    OperationCancelled,
)
from dexmani_real.robot.home import HomeConfigurationError, HomePathRejected, home_robot

logger = logging.getLogger(__name__)


def operator_home(robot, environment, epoch, *, poll_operator=None) -> bool:
    """HOME 已确认停机后可回到待命。设备故障由会话处理。"""
    try:
        home_robot(robot, environment=environment, cancel_epoch=epoch, poll_operator=poll_operator)
    except (HomeConfigurationError, HomePathRejected, FeedbackUnavailable, HomeTimeout) as exc:
        robot.check_health()
        logger.warning("本次 HOME 未完成：%s", exc)
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("HOME 已取消：%s", exc)
    else:
        return True
    return False


def calibrate_tactile(robot, epoch, *, poll_operator=None):
    try:
        robot.calibrate_tactile(no_contact=True, cancel_epoch=epoch, poll_operator=poll_operator)
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("触觉校准已取消：%s", exc)
