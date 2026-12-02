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


class OperatorActions:
    def __init__(self, robot: Robot, environment: EnvironmentConfig):
        self._robot = robot
        self._environment = environment

    def home(
        self, cancel_epoch: int, *, poll_operator: Callable[[], bool] | None = None,
    ) -> OperatorActionResult:
        try:
            home_robot(
                self._robot, environment=self._environment,
                cancel_epoch=cancel_epoch, poll_operator=poll_operator,
            )
        except (HomeConfigurationError, HomePathRejected) as exc:
            self._robot.check_health()
            return OperatorActionResult(OperatorActionStatus.REJECTED, error=exc)
        except (FeedbackUnavailable, HomeTimeout) as exc:
            return OperatorActionResult(OperatorActionStatus.UNAVAILABLE, error=exc)
        except OperationCancelled as exc:
            return self._cancelled(cancel_epoch, exc)
        return OperatorActionResult(OperatorActionStatus.COMPLETED)

    def calibrate_tactile(
        self, cancel_epoch: int, *, poll_operator: Callable[[], bool] | None = None,
    ) -> OperatorActionResult:
        if not self._robot.hand_config.enabled:
            return OperatorActionResult(OperatorActionStatus.UNSUPPORTED)
        try:
            value = self._robot.calibrate_tactile(
                no_contact=True, cancel_epoch=cancel_epoch, poll_operator=poll_operator,
            )
        except OperationCancelled as exc:
            return self._cancelled(cancel_epoch, exc)
        return OperatorActionResult(OperatorActionStatus.COMPLETED, value=value)

    def _cancelled(self, cancel_epoch: int, error: OperationCancelled) -> OperatorActionResult:
        if not self._robot.operation_cancelled(cancel_epoch):
            raise error
        return OperatorActionResult(OperatorActionStatus.CANCELLED, error=error)
