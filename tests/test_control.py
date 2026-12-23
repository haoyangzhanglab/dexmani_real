from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.configs.real import RealConfig
from dexmani_real.deploy.model_interface import PolicyWorker
from dexmani_real.devices import commands
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.hand import process as hand_process
from dexmani_real.runtime import streams
from dexmani_real.teleop.episode import TeleopEpisode
from dexmani_real.teleop.follow import VRFollower
from dexmani_real.teleop.retargeting.landmarks import HandShape
from dexmani_real.teleop.teleoperator import VRTeleoperator


def test_fault_priority_and_authority():
    motion = MotionAuthority()
    epoch = motion.cancel_epoch
    motion.stop_signal.set()
    assert motion.operation_current(epoch) and not motion.streaming_allowed(epoch)
    motion.hand_safety.hold_failed_ns.value = 10
    motion.hand_safety.overcurrent_ns.value = 20
    assert motion.hand_safety.recovery_after_ns == 20
    with pytest.raises(commands.HandOvercurrent):
        motion.hand_safety.require_ready()
    motion.hand_safety.overcurrent_ns.value = 0
    assert motion.hand_safety.recovery_after_ns == 10
    with pytest.raises(commands.FeedbackUnavailable, match="保持失败"):
        motion.hand_safety.require_ready()
    motion.hand_safety.hold_failed_ns.value = 0
    motion.hand_safety.require_ready()
    motion.request_stop()
    assert not motion.operation_current(epoch)


def test_hand_gap_and_deadline(monkeypatch):
    now = 1_000_000_000
    monkeypatch.setattr(hand_process, "time", SimpleNamespace(monotonic_ns=lambda: now))
    motion = MotionAuthority()
    hand = hand_process.XHandProcess(RealConfig().hand, motion=motion, strict_crc=True)
    try:
        hand.io.stream_gap_ns.value = hand.feedback_timestamp_ns = now - 2
        assert hand.feedback_interrupted()
        hand.feedback_timestamp_ns = now
        assert not hand.feedback_interrupted() and hand.feedback_interrupted(now - 3)
        hand.io.read_due_ns.value = now + 1
        hand.io.next_send_ns.value = now + 2
        deadline = now + 2 + hand.cfg.submission_budget_ns
        assert not hand.submission_fits(deadline) and hand.submission_fits(deadline + 1)
        hand.io.read_due_ns.value = now
        assert not hand.submission_fits(deadline + 1)
    finally:
        hand.disconnect()


def test_model_completion_cannot_bypass_stop_or_timeout():
    worker = PolicyWorker()
    task: Future[int] = Future()
    worker._task = task
    assert worker.collect() is None
    task.set_exception(TimeoutError("worker failure"))
    assert worker.collect(lambda: False, timeout_s=0) is None
    with pytest.raises(TimeoutError, match="preparation timed out"):
        worker.collect(lambda: None, timeout_s=0)
    assert not worker.idle
    with pytest.raises(TimeoutError, match="worker failure"):
        worker.collect()
    assert worker.idle


def arm_only_session():
    cfg = RealConfig()
    config = replace(cfg, hand=replace(cfg.hand, enabled=False))
    op = VRTeleoperator(config, np.eye(3))
    camera = SimpleNamespace(latest_sequence=10)
    channels = SimpleNamespace(camera=camera, vr=None, cloud=None, vr_connection_epoch=SimpleNamespace(value=2))
    robot = SimpleNamespace(targets=commands.CommandStream(op.period_ns), feedback_streams=dict)
    return SimpleNamespace(
        teleoperator=op,
        robot=robot,
        motion=MotionAuthority(),
        runtime=config,
        sensors=SimpleNamespace(channels=channels),
    )


def test_gaps_merge_and_deadline_uses_actual_slot(monkeypatch):
    session = arm_only_session()
    episode = TeleopEpisode(session, 1)
    now = 1_000_000_000
    dt = episode.targets.period_ns
    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic_ns=lambda: now))
    assert not episode.open_tick(now, "TELEOP")
    episode.mark_gap()
    episode.mark_gap()
    now += 3 * dt
    assert episode.open_tick(now, "TELEOP")
    assert episode.tick is not None
    assert episode.tick["generation"] == 1 and episode.tick["slot"] == 3
    assert episode.tick["camera_floor"] == 11
    assert episode.tick_deadline() == now + dt
    episode.deadline_ns = now + dt - 1
    assert episode.tick_deadline() == episode.deadline_ns
    episode.targets.last = commands.CommandSubmission(now, now + 1, commands.ARM_HOLD, now + dt - 2, stage="complete")
    assert episode.tick_deadline() == now + dt - 2
    assert episode.tick_deadline(now + dt - 3) == now + dt - 3
    now += dt
    assert not episode.open_tick(now, "TELEOP")
    assert episode.tick["generation"] == 1


def test_vr_pair_and_connection_change():
    session = arm_only_session()
    op = session.teleoperator
    follower = VRFollower(op, session.sensors.channels)

    def frame(i):
        stamp = 1_000_000_000 + i * op.period_ns
        vr = {
            "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1.0, 0, 0, 0]),
            "wrist_recv_ts_ns": stamp,
            "wrist_sequence_id": i,
            "recv_ts_ns": stamp,
            "connection_epoch": 2,
        }
        return SimpleNamespace(
            vr=vr, control_timestamp_ns=stamp + 10, arm={"qpos": np.array([session.runtime.arm.home_qpos])}
        )

    assert follower.follow(frame(1), None) == "gap"
    assert follower.follow(frame(1), None) == "pending"
    decision = follower.follow(frame(2), None)
    assert not isinstance(decision, str)
    target, initial = decision
    assert target.command is not None
    assert target.command.hand_qpos is None and initial is None
    assert op.wrist is None
    session.sensors.channels.vr_connection_epoch.value += 1
    assert follower.source_issue(frame(2)) == "tracking_lost"
    jumped = frame(3)
    jumped.vr["wrist_pos"][0] = 1
    assert follower.follow(jumped, None) == "tracking_lost"
    follower.begin()
    row = frame(4)
    assert follower.connected
    assert follower.packet_issue(row, row.control_timestamp_ns) == "vr_waiting_for_current_connection"
    row.vr["connection_epoch"] = session.sensors.channels.vr_connection_epoch.value
    assert follower.packet_issue(row, row.control_timestamp_ns) is None


def test_joint_commit_is_atomic_and_resend_keeps_estimate():
    pytest.importorskip("nlopt")
    config = RealConfig()
    op = VRTeleoperator(config, np.eye(3))
    row = SimpleNamespace(
        arm={"qpos": np.array([config.arm.home_qpos])},
        hand={"qpos": np.array([config.hand.home_qpos_rad])},
        vr={
            "wrist_pos": np.zeros(3),
            "wrist_quat_wxyz": np.array([1.0, 0, 0, 0]),
            "wrist_recv_ts_ns": 100,
            "landmarks_recv_ts_ns": 100,
        },
    )
    shape = HandShape(np.zeros((5, 3)), np.zeros(10), np.tile([0.0, 0.0, 1.0], (5, 1)), 0.08, np.zeros(4))
    target = op.get_action(row, shape, reanchor=False)
    command = target.command
    assert command is not None

    def submit(stamp):
        return commands.CommandSubmission(
            stamp,
            stamp + 10,
            command,
            stamp + 100,
            stage="complete",
            arm_published_ns=stamp + 1,
            hand_writes=[commands.HandWrite(stamp + 4, 0, stamp + 2)],
            hand_confirmed_ns=stamp + 5,
        )

    op.commit(submit(100), target)
    previous = op.ik_reference
    with pytest.raises(ValueError, match="backwards"):
        op.commit(submit(90), target)
    assert op.ik_reference is previous
    op.commit(
        submit(200),
        replace(
            target, command=None, wrist=replace(target.wrist, source_ns=200), hand_estimate=None, reason="rejected"
        ),
    )
    assert op.hand_reference is not None
    assert op.hand_reference.reply_ns == 204
    assert op.hand_reference.estimate is target.hand_estimate and op.wrist is target.wrist
    op.clear()
    assert op.wrist is op.hand_reference is op.ik_reference is None
