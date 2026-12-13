"""遥操作和策略实验共用的按键语义。"""

import logging
from collections.abc import Sequence

from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HomeTimeout,
    OperationCancelled,
)
from dexmani_real.robot.home import HomeConfigurationError, HomePathRejected, home_robot
from dexmani_real.runtime.state import RunEndReason

logger = logging.getLogger(__name__)


def terminal_action(keys: Sequence[str]) -> tuple[RunEndReason, str] | None:
    """键盘线程已立即请求停止，主线程只取同批按键中优先级最高的结束原因。"""
    if "esc" in keys:
        return RunEndReason.ESTOP, "estop"
    if "q" in keys:
        return RunEndReason.QUIT, "quit"
    if "d" in keys:
        return RunEndReason.OPERATOR, "discard"
    if "s" in keys or "c" in keys:
        return RunEndReason.OPERATOR, "stop"
    return None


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
    """仅响应待命时的 T 键，由操作者确认五指无接触。"""
    try:
        robot.calibrate_tactile(cancel_epoch=epoch, poll_operator=poll_operator)
    except OperationCancelled as exc:
        if not robot.operation_cancelled(epoch):
            raise
        logger.info("触觉校准已取消：%s", exc)
