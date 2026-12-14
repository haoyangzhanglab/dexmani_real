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


def handle_idle_keys(
    keys: Sequence[str], keyboard, robot, environment, *, poll_operator=None, audio=None,
) -> int | None:
    """同一批按键仅接纳首个待命操作。B 返回试次代次，H/T 同步完成后继续待命。"""
    key = next((key for key in keys if key in {"b", "h", "t"}), None)
    if key is None or (epoch := keyboard.accept_operation()) is None:
        return None
    if key == "b":
        return epoch  # begin_trial 在锁内复核代次。
    if key == "t":
        if not robot.hand_config.enabled:
            logger.info("T ignored: hand is disabled")
            return None
        logger.info("正在校准触觉，请保持五指无接触。可按 S 或 Esc 中断。")
        try:
            robot.calibrate_tactile(cancel_epoch=epoch, poll_operator=poll_operator)
        except OperationCancelled as exc:
            if not robot.operation_cancelled(epoch):
                raise
            logger.info("触觉校准已取消：%s", exc)
        return None

    with robot.motion.lock:
        if not robot.motion.operation_current(epoch):
            return None
        robot.motion.stop_signal.set()
    if robot.operation_cancelled(epoch, poll_operator):
        return None
    logger.info("正在回初始位…")
    if audio is not None:
        audio.play("home")
    if operator_home(robot, environment, epoch, poll_operator=poll_operator):
        logger.info("已回初始位，按 B 开始。")
        if audio is not None:
            audio.play("home_done")
    if poll_operator is not None:
        robot.check_health()
        poll_operator()
    return None
