from unittest.mock import Mock

import pytest

from dexmani_real.config.real import RealConfig
from dexmani_real.deployment import session
from dexmani_real.deployment.dagger import DaggerPolicySession
from dexmani_real.runtime.keyboard import TERMINAL_KEY_PRIORITY, TERMINAL_KEYS
from dexmani_real.runtime.state import RunEndReason
from dexmani_real.teleop.loop import TeleopLoop


def test_terminal_key_definitions():
    assert TERMINAL_KEY_PRIORITY == ("esc", "q", "d", "s", "c")
    assert TERMINAL_KEYS == frozenset(TERMINAL_KEY_PRIORITY)
    assert session.TERMINAL_KEYS is TERMINAL_KEYS


@pytest.mark.parametrize(("commands", "expected"), [
    (["b", "c", "s", "d", "q", "esc"], "esc"),
    (["b", "c", "s", "d", "q"], "q"),
    (["b", "c", "s", "d"], "d"),
    (["b", "c", "s"], "s"),
    (["b", "c"], "c"),
    (["b"], "b"),
])
@pytest.mark.parametrize("blocking", [False, True])
def test_teleop_command_priority(commands, expected, blocking):
    loop = TeleopLoop(
        Mock(), RealConfig(), Mock(), control_dt_ns=1, task_label=None, sensors=None,
        controller=None, recording_dir=None, max_duration_s=None, keyboard=Mock(), audio=Mock(),
    )
    loop.handle_operator_command = Mock()
    if blocking:
        loop.keyboard.poll.return_value = (commands, False)
        handled = loop.poll_terminal_keys()
        assert handled == (expected in TERMINAL_KEYS)
        if not handled:
            loop.handle_operator_command.assert_not_called()
            return
    else:
        loop.handle_commands(commands)
    loop.handle_operator_command.assert_called_once_with(expected)


@pytest.mark.parametrize("terminal", TERMINAL_KEY_PRIORITY)
def test_dagger_terminal_key_blocks_handover(terminal):
    dagger = DaggerPolicySession(RealConfig(), policy=None)
    dagger.episode = Mock()
    dagger.handle_command_batch(["v", terminal])
    dagger.episode.toggle.assert_not_called()


def test_dagger_v_alone_triggers_handover():
    dagger = DaggerPolicySession(RealConfig(), policy=None)
    dagger.episode = Mock()
    dagger.handle_command_batch(["v"])
    dagger.episode.toggle.assert_called_once_with()


@pytest.mark.parametrize(("terminals", "reason"), [
    (["s", "q", "esc"], RunEndReason.ESTOP),
    (["d", "q"], RunEndReason.QUIT),
    (["d"], RunEndReason.OPERATOR),
    (["s"], RunEndReason.OPERATOR),
    (["c"], RunEndReason.OPERATOR),
])
def test_policy_terminal_batch_stops_episode_before_admitting_commands(terminals, reason):
    policy = session.PolicySession(RealConfig(), policy=None)
    policy.episode = Mock()
    policy.keyboard = Mock()
    assert policy.handle_command_batch(["b", *terminals]) is None
    policy.episode.stop.assert_called_once_with("operator input", run_end_reason=reason)
    assert policy.runtime_state.motion.estop_request == ("esc" in terminals)
    policy.keyboard.accept_operation.assert_not_called()
