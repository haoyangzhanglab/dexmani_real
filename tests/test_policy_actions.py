import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.control.actions import ActionMapper
from dexmani_real.control.ik import IKResult
from dexmani_real.deployment.inference import PolicyWorker, wait_for_model
from dexmani_real.deployment.observation import ObservationBuilder
from dexmani_real.deployment.preflight import resolve_deployment_config
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.robot.commands import (
    HandTargetRejected,
    RobotCommand,
    RobotError,
    validate_hand_target,
)
from dexmani_real.robot.system import Robot, RobotState
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import ObservationNeeds
from dexmani_real.runtime.state import SessionState

IDENTITY_ROT6D = [1, 0, 0, 0, 1, 0]
EEF_POSITION = [0.25, 0.0, 0.3]


def feedback():
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["timestamp_ns"] = hand["timestamp_ns"] = time.monotonic_ns()
    hand["qpos"] = HandConfig().home_qpos_rad
    return RobotState(arm, hand)


def mapper(runtime):
    solver = Mock(workspace=np.array([[-1, 1]] * 3))
    solver.measured_reference.side_effect = np.copy
    solver.solve.return_value = IKResult(qpos=np.arange(7) / 100)
    return ActionMapper(
        solver=solver, joint_limits=np.column_stack((runtime.arm.joint_limit_lower, runtime.arm.joint_limit_upper)),
        hand_enabled=runtime.hand.enabled, hand_lower_rad=runtime.hand.qpos_min_rad, hand_upper_rad=runtime.hand.qpos_max_rad,
    )


def rollout(mode, hand=None):
    runtime = RealConfig(hand=HandConfig() if hand is None else hand,
                         execution=ExecutionConfig(control_dt_s=0.05, action_steps=1))
    return Rollout(
        SessionState(), runtime, SimpleNamespace(action_mode=mode, n_obs_steps=1, future_steps=4),
        episode_cancel_epoch=1, robot=Mock(), sensors=None, observations=SimpleNamespace(needs=ObservationNeeds()),
        action_mapper=mapper(runtime), model=None, max_duration_s=None, index=1, output_dir=None,
        record_raw=False, effective_parameters={},
    )


def action_row(mode, hand):
    arm = [*EEF_POSITION, *IDENTITY_ROT6D] if mode == "eef" else [8, 0, 0, 1, 0, 0, 0]
    return np.concatenate((np.asarray(arm, dtype=hand.dtype), hand))


@pytest.mark.parametrize("mode", ["joint", "eef"])
@pytest.mark.parametrize("custom", [False, True])
def test_model_hand_endpoints(mode, custom):
    lower, upper = np.array(HandConfig().qpos_min_rad), np.array(HandConfig().qpos_max_rad)
    if custom:
        lower += np.arange(1, 13) * 0.003
        upper -= np.arange(1, 13) * 0.007
    trial = rollout(mode, HandConfig(qpos_min_rad=tuple(lower), qpos_max_rad=tuple(upper)))
    # Mirror limits fitting and FieldNormalizer.unnormalize at normalized -1/+1.
    low32, high32 = lower.astype("f4"), upper.astype("f4")
    scale = 2 / (high32 - low32)
    offset = -1 - scale * low32
    decoded_upper = (1 - offset) / scale
    if not custom:
        assert (decoded_upper.astype("f8") - upper).max() > 1.4e-7
    for endpoint in (
        low32, high32, (-1 - offset) / scale, decoded_upper,
        np.nextafter(low32, -np.inf, dtype="f4"), np.nextafter(high32, np.inf, dtype="f4"),
    ):
        for joint in range(12):
            # Mixed row keeps the other eleven in-range predictions observable.
            hand = ((low32 + high32) / 2).copy()
            hand[joint] = endpoint[joint]
            action = action_row(mode, hand)
            original = action.copy()
            prepared = trial.prepare_command(action, feedback())
            assert prepared is not None, trial.result.termination_details
            command, _ = prepared
            expected = np.clip(hand.astype("f8"), lower, upper)
            np.testing.assert_array_equal(validate_hand_target(command.hand_qpos, lower, upper), expected)
            np.testing.assert_array_equal(action, original)
            if mode == "joint":
                np.testing.assert_array_equal(command.arm_qpos, np.clip(action[:7], *trial.action_mapper.joint_limits.T))
            else:
                np.testing.assert_array_equal(command.arm_qpos, np.arange(7) / 100)
                pose = trial.action_mapper.solver.solve.call_args.args[0]
                np.testing.assert_array_equal(pose.p, action[:3])
                np.testing.assert_array_equal(pose.q, [1, 0, 0, 0])


@pytest.mark.parametrize("mode", ["joint", "eef"])
@pytest.mark.parametrize("bad", ["short", "long", "substantial", "just_below", "just_above", "nan", "inf", "-inf"])
def test_invalid_model_hand_ends_trial(mode, bad):
    trial = rollout(mode)
    hand = trial.runtime.hand.home_qpos_rad
    if bad == "short":
        hand = hand[:1]  # A single hand value must never broadcast to all joints.
    elif bad == "long":
        hand = np.append(hand, hand[-1])
    elif bad == "substantial":
        hand[0] = trial.action_mapper.hand_upper[0] + 0.01
        hand[1] = trial.action_mapper.hand_upper[1] + 1e-8
    elif bad == "just_below":
        hand[0] = np.nextafter(trial.action_mapper.hand_lower[0] - 2 * np.finfo("f4").eps, -np.inf)
    elif bad == "just_above":
        hand[0] = np.nextafter(trial.action_mapper.hand_upper[0] + 2 * np.finfo("f4").eps, np.inf)
    else:
        hand[0] = float(bad)
    assert trial.prepare_command(action_row(mode, hand), feedback()) is None
    assert "XHand" in trial.result.termination_details


@pytest.mark.parametrize("mode", ["joint", "eef"])
def test_unparseable_hand_target_uses_action_rejection(mode):
    trial = rollout(mode)
    action = action_row(mode, trial.runtime.hand.home_qpos_rad).astype(object)
    action[-1] = "not an angle"
    assert trial.prepare_command(action, feedback()) is None
    assert "not an angle" in trial.result.termination_details


@pytest.mark.parametrize("mode", ["joint", "eef"])
def test_in_range_hand_preserves_float64_precision(mode):
    trial = rollout(mode)
    hand = trial.runtime.hand.home_qpos_rad
    hand[0] = np.nextafter(trial.action_mapper.hand_upper[0], 0.0)
    action = action_row(mode, hand)
    original = action.copy()
    command, _ = trial.prepare_command(action, feedback())
    np.testing.assert_array_equal(command.hand_qpos, hand)
    np.testing.assert_array_equal(action, original)


def test_external_hand_targets_remain_strict():
    trial = rollout("joint")
    hand = trial.runtime.hand.home_qpos_rad
    hand[0] = -1e-8
    with pytest.raises(HandTargetRejected):
        trial.action_mapper.prepare_hand(hand)
    robot = Robot(trial.runtime.arm, trial.runtime.hand, motion=trial.runtime_state.motion)
    robot.connected = True
    robot.hand = Mock(is_connected=True)
    with pytest.raises(HandTargetRejected):
        robot.send_action(RobotCommand(hand_qpos=hand), expires_ns=time.monotonic_ns() + 10**9)
    robot.hand.send_position.assert_not_called()


@pytest.mark.parametrize("mode", ["joint", "eef"])
def test_disabled_hand_contracts(mode):
    disabled = rollout(mode, HandConfig(enabled=False))
    info = disabled.policy_info
    info.control_action_dim = 19 if mode == "joint" else 21
    info.observation_fields = ("joint_state",)
    with pytest.raises(ValueError, match="hand.enabled=true"):
        resolve_deployment_config(info, disabled.runtime)
    assert disabled.action_mapper.map_joint(np.zeros(7), None).hand_qpos is None
    with pytest.raises(ValueError, match="hand-disabled"):
        disabled.prepare_command(action_row(mode, disabled.runtime.hand.home_qpos_rad), feedback())


@pytest.mark.parametrize(("rotation", "detail"), [
    ([0] * 6, "zero"),
    ([1, 0, 0, 1, 1e-6, 0], "near-collinear"),
])
def test_degenerate_rotation_rejects_only_action(rotation, detail):
    trial = rollout("eef")
    action = np.r_[EEF_POSITION, rotation, trial.runtime.hand.home_qpos_rad]
    assert trial.prepare_command(action, feedback()) is None
    assert "action_rejected" in trial.result.termination_details
    assert detail in trial.result.termination_details
    trial.action_mapper.solver.solve.assert_not_called()


def test_valid_rotation_ik_rejection():
    action = action_row("eef", HandConfig().home_qpos_rad)
    trial = rollout("eef")
    trial.action_mapper.solver.solve.return_value = IKResult(qpos=None, reason="final_eef_workspace")
    assert trial.prepare_command(action, feedback()) is None
    assert trial.result.termination_details == "action_rejected: final_eef_workspace"


def test_ik_internal_error_propagates():
    trial = rollout("eef")
    trial.action_mapper.solver.solve.side_effect = ValueError("IK residual")
    with pytest.raises(ValueError, match="IK residual"):
        trial.prepare_command(action_row("eef", HandConfig().home_qpos_rad), feedback())
    assert not trial.finished


@pytest.mark.parametrize("device_fault", [False, True])
def test_session_stops_then_accepts_next_operator_start(tmp_path, monkeypatch, device_fault):
    monkeypatch.setattr("dexmani_real.deployment.session.configure_logging", lambda: None)
    runtime = RealConfig(execution=ExecutionConfig(control_dt_s=0.01, action_steps=1))
    session = PolicySession(runtime, "test", max_duration_s=3, num_episodes=2)
    session.info = SimpleNamespace(action_mode="eef", n_obs_steps=1, future_steps=50,
                                   observation_fields=("joint_state",), data_processing={})
    session.observations = ObservationBuilder(session.info, runtime)
    session.action_mapper = mapper(runtime)
    session.effective_parameters = {}
    session.actual_processing = {}
    session.output_dir = tmp_path
    valid = action_row("eef", runtime.hand.home_qpos_rad)
    invalid = valid.copy()
    invalid[3:9] = 0
    predictions = iter((invalid, valid))
    events = []

    def predict(observation):
        events.append(("predict", session.episode.result.index))
        return np.tile(next(predictions), (50, 1))

    policy = Mock(info=session.info)
    policy.predict.side_effect = predict
    session.model = PolicyWorker(lambda: policy, build_observation=session.observations.build)

    def load_model():
        session.model.load()
        wait_for_model(session.model, stage="test load", service=lambda: None)

    monkeypatch.setattr(session, "prepare_resources", load_model)
    monkeypatch.setattr(session, "start_devices", lambda: None)
    motion = session.runtime_state.motion
    robot = session.robot = Mock(hand_config=runtime.hand, hand_feedback_pending=False, feedback_next_ns=2**63)
    robot.read_state.side_effect = feedback
    robot.stop.side_effect = lambda: events.append(("stop", session.episode.result.index))
    robot.prepare_streaming.side_effect = lambda *args, **kwargs: motion.stop_signal.clear()

    def submit(command, **kwargs):
        np.testing.assert_array_equal(command.hand_qpos, valid[9:])
        events.append(("submit", session.episode.result.index))
        if device_fault:
            raise RobotError("device fault")
        return time.monotonic_ns()

    robot.send_action.side_effect = submit

    def keys(*, timeout):
        if session.episode is None:
            index = len(session.episodes) + 1
            assert index <= 2
            events.append(("b", index))
            return ["b"], False
        if events[-1] == ("submit", 2):
            motion.request_stop()
            return ["s"], True
        time.sleep(timeout)
        return [], motion.stop_signal.is_set()

    monkeypatch.setattr(session.keyboard, "poll", keys)
    assert session.run() == int(device_fault)
    result = json.loads((tmp_path / "session_result.json").read_text())
    first, second = result["episodes"]
    assert first["termination_reason"] == "cancelled"
    assert "rot6d" in first["termination_details"] and "zero" in first["termination_details"]
    if device_fault:
        assert second["termination_reason"] == "failed"
        assert any(e["exception_type"] == "RobotError" for e in second["errors"])
    else:
        assert second["termination_reason"] == "operator"
    assert first["started_utc"] and second["started_utc"]
    assert [e for e in events if e[0] in ("b", "submit")] == [("b", 1), ("b", 2), ("submit", 2)]
    assert ("stop", 1) in events[events.index(("predict", 1)) + 1 : events.index(("b", 2))]
    assert ("stop", 2) in events[events.index(("submit", 2)) + 1 :]
