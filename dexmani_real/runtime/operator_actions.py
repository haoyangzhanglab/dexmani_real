"""Shared HOME and tactile calibration outcomes for operator commands."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HomeTimeout,
    OperationCancelled,
)
from dexmani_real.robot.home import HomeConfigurationError, HomePathRejected, home_robot

if TYPE_CHECKING:
    from dexmani_real.config.control import EnvironmentConfig
    from dexmani_real.robot.system import Robot


class OperatorActionStatus(str, Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class OperatorActionResult:
    status: OperatorActionStatus
    error: Exception | None = None
    value: bool | None = None


@dataclass
class _OperatorPoll:
    callback: Callable[[], bool] | None
    interrupted: bool = False

    def __call__(self) -> bool:
        requested = self.callback is not None and bool(self.callback())
        self.interrupted = self.interrupted or requested
        return requested


class OperatorActions:
    def __init__(self, robot: Robot, environment: EnvironmentConfig):
        self._robot = robot
        self._environment = environment

    def home(
        self, cancel_epoch: int, *, poll_operator: Callable[[], bool] | None = None,
    ) -> OperatorActionResult:
        poll = _OperatorPoll(poll_operator)
        try:
            home_robot(
                self._robot, environment=self._environment,
                cancel_epoch=cancel_epoch, poll_operator=poll,
            )
        except (HomeConfigurationError, HomePathRejected) as exc:
            self._robot.check_health()
            return OperatorActionResult(OperatorActionStatus.REJECTED, error=exc)
        except (FeedbackUnavailable, HomeTimeout) as exc:
            return OperatorActionResult(OperatorActionStatus.UNAVAILABLE, error=exc)
        except OperationCancelled as exc:
            return self._cancelled(cancel_epoch, exc, operator_interrupted=poll.interrupted)
        return OperatorActionResult(OperatorActionStatus.COMPLETED)

    def calibrate_tactile(
        self, cancel_epoch: int, *, poll_operator: Callable[[], bool] | None = None,
    ) -> OperatorActionResult:
        if not self._robot.hand_config.enabled:
            return OperatorActionResult(OperatorActionStatus.UNSUPPORTED)
        poll = _OperatorPoll(poll_operator)
        try:
            value = self._robot.calibrate_tactile(
                no_contact=True, cancel_epoch=cancel_epoch, poll_operator=poll,
            )
        except OperationCancelled as exc:
            return self._cancelled(cancel_epoch, exc, operator_interrupted=poll.interrupted)
        return OperatorActionResult(OperatorActionStatus.COMPLETED, value=value)

    def _cancelled(
        self, cancel_epoch: int, error: OperationCancelled, *, operator_interrupted: bool,
    ) -> OperatorActionResult:
        # operation_cancelled 先检查健康状态；这里仅复查授权，不再消费操作者输入。
        if self._robot.operation_cancelled(cancel_epoch) or operator_interrupted:
            return OperatorActionResult(OperatorActionStatus.CANCELLED, error=error)
        raise error
