from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.deployment.scheduler import ActionScheduler
from dexmani_real.robot.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robot.xhand.feedback import HAND_STATE_DTYPE
from dexmani_real.runtime.observation import (
    VR_NEEDS,
    check_device_feedback,
    check_observation,
)
from dexmani_real.teleop.loop import TeleopLoop
from dexmani_real.teleop.tracking import VR_RECOVERY_SAMPLES


@pytest.mark.parametrize("mode, first_index", [("sync", 0), ("async", 1), ("rtc", 0)])
def test_predictions_use_the_execution_modes_clock(mode, first_index):
    cfg = ExecutionConfig(mode=mode, action_steps=2, prefetch_steps=1, control_dt_s=0.05)
    scheduler = ActionScheduler(cfg, future_steps=5)
    scheduler.started_ns = 10
    actions = np.arange(5).reshape(-1, 1)
    now = scheduler.next_step_ns
    assert scheduler.advance(now) == 0
    request = scheduler.select(now).request
    scheduler.accept_request(request)
    scheduler.receive(actions, now + 1)
    for index in range(2):
        now = scheduler.next_step_ns
        assert scheduler.advance(now) == 0
        decision = scheduler.select(now)
        np.testing.assert_array_equal(decision.selected.action, actions[first_index + index])
        if decision.request:
            scheduler.accept_request(decision.request)
        scheduler.commit(decision.selected.arm_expires_ns)
    if mode == "rtc":
        np.testing.assert_array_equal(decision.request.prefix, actions[1:])
        assert decision.request.delay_steps == 1
    if mode == "sync":
        assert decision.request is None
    else:
        assert decision.request is not None
    # A result that finishes at its deadline can never authorize a target.
    scheduler.clear()
    now = scheduler.next_step_ns
    scheduler.advance(now)
    request = scheduler.select(now).request
    scheduler.accept_request(request)
    scheduler.receive(actions, request.deadline_ns)
    assert scheduler.select(request.deadline_ns).selected is None


def test_vr_jump_requires_distinct_samples_and_fresh_post_hold_joints():
    runtime = RealConfig()
    dt = 62_500_000
    loop = TeleopLoop(None, runtime, None, control_dt_ns=dt, task_label="test", sensors=None,
                      controller=SimpleNamespace(clear=lambda: None), recording_dir=None,
                      max_duration_s=1, keyboard=None, audio=None)
    loop.target_deadline_ns = None
    def sample(i, x, *, arm_stamp=None):
        stamp = i * dt
        arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
        hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
        arm["timestamp_ns"] = stamp if arm_stamp is None else arm_stamp
        hand["timestamp_ns"] = stamp
        vr = {
            "sequence_id": i, "wrist_sequence_id": i, "wrist_pos": np.array([x, 0, 0]),
            "wrist_quat_wxyz": np.array([1, 0, 0, 0]), "recv_ts_ns": stamp,
            "wrist_recv_ts_ns": stamp, "landmarks": np.zeros((21, 3)),
        }
        return SimpleNamespace(arm=arm, hand=hand, vr=vr, control_timestamp_ns=stamp)
    assert not loop.accept_vr_observation(sample(1, 0))
    assert not loop.accept_vr_observation(sample(2, 1))
    loop.vr_hold_since_ns = 2 * dt
    assert not loop.accept_vr_observation(sample(3, 1.01, arm_stamp=dt))
    for index in range(VR_RECOVERY_SAMPLES):
        row = sample(4 + index, 1.02 + index * 0.01)
        assert loop.accept_vr_observation(row) == (index == VR_RECOVERY_SAMPLES - 1)
    now = row.control_timestamp_ns
    assert not check_device_feedback(row, runtime, now_ns=now)
    assert not check_observation(row, runtime, VR_NEEDS, now_ns=now)
    assert check_device_feedback(row, runtime, now_ns=now + 1_000_000_000)
    assert check_observation(row, runtime, VR_NEEDS, now_ns=now + 1_000_000_000) == ["vr_stale"]


def test_vr_ik_reference_advances_only_on_submission():
    from dexmani_real.control.ik import IKSolver
    from dexmani_real.robot.commands import CommandSubmission
    from dexmani_real.teleop.vr import VRController

    runtime = RealConfig()
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    arm["qpos"] = runtime.arm.home_qpos
    row = SimpleNamespace(arm=arm, control_timestamp_ns=100, vr={
        "wrist_pos": np.zeros(3), "wrist_quat_wxyz": np.array([1., 0., 0., 0.]),
    })
    controller = VRController(IKSolver(runtime), None, runtime.teleop, np.eye(3))
    controller.reset(row)
    row.vr["wrist_pos"][0] += 0.01
    target = controller.compute_target(row, control_ns=100, on_secondary_interrupt=lambda: None)
    assert target.command is not None and target.command.hand_qpos is None
    assert controller.ik_reference is None
    assert not np.array_equal(target.command.arm_qpos, arm["qpos"][0])
    receipt = CommandSubmission(101, 200, target.command, 200, stage="complete", arm_published_ns=105)
    controller.commit(receipt, target)
    assert controller.ik_reference.submitted_ns == 105
    np.testing.assert_array_equal(controller.ik_reference.command, target.command.arm_qpos)
    np.testing.assert_array_equal(controller.wrist.previous.p, target.pose.p)


def test_joint_policy_rejects_out_of_bounds_start_before_motion():
    from dataclasses import replace
    from time import monotonic_ns

    from dexmani_real.deployment.policy_inputs import ObservationBuilder
    from dexmani_real.deployment.rollout import Rollout
    from dexmani_real.robot.system import RobotState
    from dexmani_real.runtime.state import SessionState

    runtime = replace(RealConfig(), execution=ExecutionConfig(control_dt_s=0.05, action_steps=2, prefetch_steps=1))
    session = SessionState()
    epoch = session.motion.cancel_epoch
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["qpos"][0, 0] = runtime.arm.joint_limit_upper[0] + 0.1

    def read_state():
        arm["timestamp_ns"] = hand["timestamp_ns"] = monotonic_ns()
        return RobotState(arm, hand)

    robot = SimpleNamespace(
        service_feedback=lambda: None, read_state=read_state, stop=session.motion.stop_signal.set,
        hand_feedback_pending=False, hand_config=runtime.hand,
        arm_lower=runtime.arm.joint_limit_lower, arm_upper=runtime.arm.joint_limit_upper,
    )
    info = SimpleNamespace(n_obs_steps=2, future_steps=5, observation_fields=("joint_state",))
    rollout = Rollout(session, runtime, info, episode_cancel_epoch=epoch, robot=robot,
                      observations=ObservationBuilder(info, runtime), sensors=SimpleNamespace(channels=None),
                      solver=None, model=SimpleNamespace(warmed_up=True), max_duration_s=1, index=1,
                      output_dir=None, record_raw=False, effective_parameters={})
    assert session.begin_trial(epoch)
    result = rollout.run(poll_operator=lambda: None)
    assert result.termination_reason == "preparation_failed" and result.started_utc is None
    assert "limits" in result.termination_details
    assert session.motion.stop_signal.is_set() and session.motion.accepts_operations


@pytest.fixture
def dagger_trial(tmp_path, monkeypatch):
    from dataclasses import replace
    from multiprocessing import get_context

    from dexmani_real.data.recorder import EpisodeRecorder
    from dexmani_real.deployment.dagger import DaggerRollout
    from dexmani_real.deployment.policy_inputs import ObservationBuilder
    from dexmani_real.ipc.sensors import SensorChannels
    from dexmani_real.robot.commands import HandWrite, RobotCommand
    from dexmani_real.robot.system import Robot
    from dexmani_real.runtime.state import SessionState

    clock = SimpleNamespace(ns=1_000_000_000)
    monkeypatch.setattr("time.monotonic_ns", lambda: clock.ns)
    execution = ExecutionConfig(control_dt_s=0.05, action_steps=2, prefetch_steps=1, hoi_max_age_s=0.04)
    runtime = replace(RealConfig(), execution=execution)
    session = SessionState()
    info = SimpleNamespace(n_obs_steps=2, future_steps=5, observation_fields=("joint_state", "object_pointcloud"))
    channels = SensorChannels(get_context("spawn"), camera=replace(runtime.camera, width=16, height=16), hoi=True, vr=True)
    channels.hoi_request.write(episode_id=1, after_ns=clock.ns, after_sequence=0)
    arm = np.zeros(1, dtype=ARM_STATE_DTYPE)
    hand = np.zeros(1, dtype=HAND_STATE_DTYPE)
    arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns - 1
    holds = []

    def submit_arm(command, **kwargs):
        if command.arm_hold:
            holds.append("arm")
        return clock.ns

    def hold_hand(sample, *, writes, **kwargs):
        holds.append("hand")
        writes.append(HandWrite(clock.ns, robot.hand.hold_code))
        return robot.hand.hold_code

    def publish_vision():
        seq = channels.camera_ring.write(timestamp_ns=clock.ns, rgb=0, depth=0)
        channels.hoi_ring.write(episode_id=1, timestamp_ns=clock.ns, source_camera_sequence=seq, object_pointcloud=0)
        channels.vr_ring.write(
            wrist_pos=0, wrist_quat_wxyz=[1, 0, 0, 0], landmarks=0, recv_ts_ns=clock.ns,
            wrist_recv_ts_ns=clock.ns, landmarks_recv_ts_ns=clock.ns, wrist_sequence_id=seq,
            landmarks_sequence_id=seq, connection_epoch=channels.vr_connection_epoch.value,
        )

    robot = Robot(runtime.arm, runtime.hand, motion=session.motion)
    robot.connected = True
    robot.arm = SimpleNamespace(is_connected=True, check_error=lambda: None, snapshot=lambda: arm, submit=submit_arm)

    def read_hand():
        robot.hand.feedback_timestamp_ns = int(hand["timestamp_ns"][0])
        return hand.copy()

    robot.hand = SimpleNamespace(
        latest_feedback=read_hand, hold=hold_hand, hold_code=0, last_read_crc_ns=0,
        feedback_timestamp_ns=clock.ns - 1, hold_feedback_max_age_s=0.1, is_connected=True, check_error=lambda: None,
        submit=lambda q, *, writes, **kwargs: writes.append(HandWrite(clock.ns, 0)),
    )
    target = RobotCommand(runtime.arm.home_qpos, runtime.hand.home_qpos_rad)
    controller = SimpleNamespace(
        config=runtime.teleop, clear=lambda: None, reset=lambda *args, **kwargs: None, commit=lambda *args: None,
        hand_retargeter=SimpleNamespace(anchor_step=lambda *args, **kwargs: np.zeros(12)),
        compute_target=lambda *args, **kwargs: SimpleNamespace(command=target),
    )
    rollout = DaggerRollout(session, runtime, info, episode_cancel_epoch=session.motion.cancel_epoch,
                            robot=robot, observations=ObservationBuilder(info, runtime),
                            sensors=SimpleNamespace(channels=channels), solver=None,
                            model=SimpleNamespace(future=None, poll=lambda: None), max_duration_s=None, index=1,
                            output_dir=tmp_path, record_raw=True, effective_parameters={},
                            controller=controller)
    recorder = EpisodeRecorder(tmp_path, control_hz=20, hand=None)
    recorder.pending_segment_start = False
    rollout.recording.recorder = recorder
    rollout.scheduler.started_ns = clock.ns
    return rollout, clock, arm, hand, holds, publish_vision


@pytest.mark.parametrize("interruption", ["recorder", "hoi"])
def test_dagger_return_keeps_hold_until_new_standstill_feedback(dagger_trial, interruption):
    rollout, clock, arm, hand, holds, publish_vision = dagger_trial
    recorder = rollout.recording.recorder
    rollout.phase = "EXPERT"
    rollout.expert_deadline_ns = clock.ns + 1_000_000_000
    rollout.toggle()
    assert holds == ["arm", "hand"] and recorder.pending_segment_start
    rollout.step()
    assert rollout.phase == "RETURN_PENDING"
    arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
    rollout.step()
    rollout.step()  # 重读同一帧也不能确认物理停稳。
    assert rollout.phase == "RETURN_PENDING" and holds == ["arm", "hand"]

    # Acknowledged hold and a settled arm, with one finger still moving.
    for _ in range(8):
        clock.ns += rollout.scheduler.dt_ns
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
        hand["qpos"][0, 1] += 0.03
        rollout.step()
        assert rollout.phase == "RETURN_PENDING"

    rollout.model.future = object()
    for _ in range(8):
        clock.ns += rollout.scheduler.dt_ns
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
        rollout.step()
    assert rollout.phase == "RETURN_PENDING"
    rollout.model.future = None
    publish_vision()
    rollout.step()
    assert (rollout.phase, rollout.state) == ("POLICY", "RESUMING")
    assert rollout.hold_ns is not None and holds == ["arm", "hand"]

    if interruption == "recorder":
        recorder._record_error("writer", OSError("writer failed"))
        with pytest.raises(OSError, match="writer failed"):
            rollout.step()
        return

    # 首条策略动作提交前 HOI 过期。视觉恢复后仍需重新保持并确认停稳。
    clock.ns += rollout.scheduler.dt_ns
    arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
    rollout.step()
    assert (rollout.phase, rollout.state) == ("RETURN_PENDING", "HOI_HOLD")
    publish_vision()
    rollout.step()
    rollout.step()
    assert (rollout.phase, rollout.state) == ("RETURN_PENDING", "RESUMING")
    assert rollout.hold_ns == clock.ns


@pytest.mark.parametrize("warned_hold", [False, True])
def test_dagger_takeover_requires_stability_after_latest_confirmed_hand_hold(dagger_trial, warned_hold):
    from dexmani_real.robot.xhand.driver import OVERCURRENT_WARNING_CODE

    rollout, clock, arm, hand, holds, publish_vision = dagger_trial
    start = clock.ns
    if warned_hold:
        rollout.robot.hand.hold_code = OVERCURRENT_WARNING_CODE
    rollout.toggle()
    assert holds == ["arm", "hand"]
    # After a warning, even a stationary hand waits for a clean hold at the scheduled refresh.
    # Otherwise the hand moves until 0.70 s, then becomes quiet just before that refresh.
    rollout.robot.hand.hold_code = 0
    for tick in range(1, 28):
        clock.ns += rollout.scheduler.dt_ns
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
        if not warned_hold and tick <= 14:
            hand["qpos"][0, 1] += 0.03
        publish_vision()
        rollout.step()
        if tick < 27:
            assert rollout.phase == "TAKEOVER_PENDING"
            assert rollout.hold_ns == start
        if tick == 20:
            assert holds == ["arm", "hand"] * 2 and rollout.hand_hold_ns == clock.ns
    # The first post-refresh query is at 1.05 s. It has a full dwell at 1.35 s.
    assert rollout.phase == "EXPERT" and rollout.recording.recorder.queue.qsize() == 1


def test_dagger_takeover_restarts_dwell_after_crc_between_polls(dagger_trial):
    rollout, clock, arm, hand, holds, publish_vision = dagger_trial
    rollout.toggle()
    for tick in range(1, 12):
        clock.ns += rollout.scheduler.dt_ns
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
        if tick == 5:
            rollout.robot.hand.last_read_crc_ns = clock.ns - 1
        rollout.robot.service_feedback()
        publish_vision()
        rollout.step()
        if tick < 11:
            assert rollout.phase == "TAKEOVER_PENDING"
    assert rollout.phase == "EXPERT" and holds == ["arm", "hand"]


def test_dagger_return_refresh_retires_prediction_without_submitting_hold_twice(dagger_trial):
    rollout, clock, arm, hand, holds, publish_vision = dagger_trial
    rollout.phase = "EXPERT"
    rollout.expert_deadline_ns = clock.ns + 1_000_000_000
    rollout.toggle()
    first_hold = rollout.hold_ns
    rollout.model.future = object()

    def predict(*args, **kwargs):
        rollout.model.future = object()

    rollout.model.predict = predict
    for tick in range(1, 21):
        clock.ns += rollout.scheduler.dt_ns
        arm["timestamp_ns"] = hand["timestamp_ns"] = clock.ns
        publish_vision()
        if tick == 18:
            rollout.model.future = None
        rollout.step()
        if tick == 19:
            assert rollout.phase == "POLICY" and rollout.scheduler.query is not None
    assert rollout.phase == "RETURN_PENDING" and rollout.retired_deadline_ns is not None
    assert rollout.hold_ns == first_hold and holds == ["arm", "hand"] * 2
