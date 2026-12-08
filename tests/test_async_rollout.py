import json
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.control.actions import ActionMapper
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.preflight import resolve_deployment_config
from dexmani_real.deployment.rollout import MODEL_HAND_ROUNDOFF_RAD, Rollout
from dexmani_real.deployment.session import PolicySession
from dexmani_real.robot.commands import HandCommandUnconfirmed, OperationCancelled
from dexmani_real.runtime.observation import Observation, ObservationNeeds


class ManualExecutor:
    """Advance the worker independently of the control clock."""

    def submit(self, func, *args, **kwargs):
        self.run = partial(func, *args, **kwargs)
        self.future = Future()
        self.future.set_running_or_notify_cancel()
        return self.future

    def finish(self):
        try:
            result = self.run()
        except ValueError as exc:
            self.future.set_exception(exc)
        else:
            self.future.set_result(result)


@pytest.fixture
def action_mode():
    return "joint"


@pytest.fixture
def rollout_setup(monkeypatch, request, action_mode):
    clock = Mock(return_value=1_000_000_000)
    monkeypatch.setattr("time.monotonic_ns", clock)
    executor = ManualExecutor()
    monkeypatch.setattr(
        "dexmani_real.deployment.inference.ThreadPoolExecutor",
        lambda **kwargs: executor,
    )
    mode, steps, prefetch = getattr(request, "param", ("async", 3, 1))
    info = SimpleNamespace(
        control_dt_s=0.05,
        n_action_steps=steps,
        n_obs_steps=3,
        future_steps=8,
        action_mode=action_mode,
        control_action_dim=21 if action_mode == "eef" else 19,
        observation_fields=(),
    )
    cfg = resolve_deployment_config(
        info,
        RealConfig(execution=ExecutionConfig(mode=mode, prefetch_steps=prefetch)),
    )
    monkeypatch.setattr("dexmani_real.control.actions.IKSolver", Mock())
    mapper = ActionMapper(action_mode, cfg)
    build = Mock(side_effect=lambda rows: rows)
    worker = PolicyWorker(None, build_observation=build)
    worker.model = Mock(info=info)
    robot = Mock(hand_feedback_pending=False)
    def submit(command, **kwargs):
        return Mock(stage="complete", command=command, arm_published_ns=clock(), action_timing=(clock(), clock()))

    robot.send_action.side_effect = submit
    observations = Mock(needs=ObservationNeeds())
    observations.project.side_effect = lambda row: row.control_timestamp_ns
    roll = Rollout(
        Mock(),
        cfg,
        info,
        episode_cancel_epoch=0,
        robot=robot,
        observations=observations,
        sensors=Mock(),
        action_mapper=mapper,
        model=worker,
        max_duration_s=None,
        index=1,
        output_dir=None,
        record_raw=False,
        effective_parameters={},
    )
    roll.runtime_state.motion.stop_signal.is_set.return_value = False

    def read():
        stamp = clock()
        return Observation(
            {"timestamp_ns": [stamp], "qpos": [np.zeros(7)]},
            {"timestamp_ns": [stamp]},
            {"timestamp_ns": stamp},
            None,
            None,
            stamp,
            control_timestamp_ns=stamp,
        )

    robot.read_state.side_effect = read
    roll.read_observations = lambda **kwargs: (read(), read())

    def tick(slot):
        clock.return_value = roll.scheduler.started_ns + slot * roll.scheduler.dt_ns
        roll.step()

    def complete(base):
        actions = np.zeros((info.future_steps, info.control_action_dim))
        actions[:, 0] = (base + np.arange(info.future_steps)) / 64
        if action_mode == "eef":
            actions[:, 3:9] = [1, 0, 0, 0, 1, 0]
        actions[:, -12:] = (np.asarray(cfg.hand.qpos_min_rad) + cfg.hand.qpos_max_rad) / 2
        worker.model.predict.return_value = actions
        executor.finish()

    def targets():
        commands = [c.args[0] for c in robot.send_action.call_args_list]
        return [None if c.arm_hold else c.arm_qpos[0] * 64 for c in commands]

    return SimpleNamespace(
        roll=roll,
        clock=clock,
        tick=tick,
        complete=complete,
        targets=targets,
        executor=executor,
        build=build,
    )


@pytest.fixture
def session(rollout_setup):
    rollout_setup.roll.scheduler.started_ns = rollout_setup.clock()
    rollout_setup.tick(0)
    return rollout_setup


@pytest.mark.parametrize(
    "rollout_setup, prefetch, handoffs",
    [
        (("async", 8, None), 4, (8, 12, 16, 20, 24)),
        (("async", 5, None), 4, (6, 10, 14, 18, 22)),
        (("async", 3, None), 3, (4, 7, 10, 13, 16)),
        (("async", 8, 2), 2, (8, 14, 20, 26, 32)),
    ],
    indirect=["rollout_setup"],
)
def test_continuous_handoff_needs_no_hold(session, prefetch, handoffs):
    s = session
    scheduler = s.roll.scheduler
    assert scheduler.prefetch_steps == prefetch
    s.complete(0)
    expected_actions = []
    first_slot, observation_slot = 1, 0
    for chunk, handoff in enumerate(handoffs):
        request_slot = handoff - prefetch
        for slot in range(first_slot, handoff):
            s.tick(slot)
            expected_actions.append(10 * chunk + slot - observation_slot)
            if slot < request_slot:
                assert scheduler.query is None
            else:
                assert scheduler.query.slot == request_slot
                assert scheduler.query.handoff_slot == handoff
        s.clock.return_value = scheduler.started_ns + handoff * scheduler.dt_ns - 1
        s.complete(10 * (chunk + 1))
        first_slot, observation_slot = handoff, request_slot
    s.tick(first_slot)
    expected_actions.append(10 * len(handoffs) + prefetch)
    assert s.targets() == expected_actions
    assert s.roll.state == "RUNNING" and not s.roll.finished
    s.roll.robot.hold_hand.assert_not_called()
    s.roll.model.model.reset_episode.assert_called_once()


@pytest.mark.parametrize("rollout_setup", [("async", 3, 2)], indirect=True)
def test_observation_work_crossing_handoff_can_use_a_ready_prediction(session):
    s = session
    s.complete(0)
    s.tick(1)
    s.tick(2)
    s.complete(20)

    def project(row):
        s.clock.return_value += s.roll.scheduler.dt_ns
        return row.control_timestamp_ns

    s.roll.observations.project.side_effect = project
    s.tick(3)
    assert s.targets() == [1, 2]
    s.roll.observations.project.side_effect = lambda row: row.control_timestamp_ns
    s.roll.step()
    assert s.targets() == [1, 2, 22]
    s.roll.robot.hold_hand.assert_not_called()


def test_missed_prefetch_holds_and_starts_a_new_recorded_segment(session):
    s = session
    roll = s.roll
    recorder = roll.recording.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
    s.complete(0)
    s.tick(1)
    assert recorder.queue.get_nowait()[2]
    roll.ik_reference = object()
    s.tick(4)
    assert roll.state == "RESUMING" and not roll.history and roll.ik_reference is None
    assert (
        roll.scheduler.plan is None
        and roll.scheduler.query is None
        and roll.scheduler.reset_pending
    )
    assert s.targets() == [1, None] and recorder.queue.empty()
    roll.robot.hold_hand.assert_called_once_with(check_abort=roll.check_motion)
    s.tick(5)
    s.complete(20)
    assert s.build.call_args.args[0] == (s.clock(),) * 3
    s.tick(6)
    assert s.targets() == [1, None, 21] and roll.state == "RUNNING"
    assert recorder.queue.get_nowait()[2]
    assert roll.result.skipped_slots == 2


def starve_with_future(s):
    s.complete(0)
    for slot in (1, 2, 3):
        s.tick(slot)
    retired = s.roll.model.future
    deadline = s.roll.scheduler.query.deadline_ns
    s.tick(4)
    assert s.targets() == [1, 2, 3, None] and retired.running()
    assert s.roll.state == "RESUMING" and s.roll.scheduler.query is None
    s.tick(5)
    assert s.roll.model.future is retired and not s.roll.history
    return deadline


def test_retired_result_is_discarded_even_when_polled_after_deadline(session):
    s = session
    deadline = starve_with_future(s)
    s.clock.return_value = deadline - 1
    s.complete(40)
    s.tick(11)  # slot 3 request + 8 prediction steps
    assert not s.roll.finished and s.roll.state == "RESUMING"
    assert s.targets() == [1, 2, 3, None]
    s.complete(20)
    assert s.build.call_args.args[0] == (s.clock(),) * 3
    assert s.roll.model.model.reset_episode.call_count == 2
    s.tick(12)
    assert s.targets() == [1, 2, 3, None, 21] and s.roll.state == "RUNNING"
    assert s.roll.snapshot_result().inference_ms["count"] == 3


def test_failed_retired_prediction_releases_worker_and_propagates_error(session):
    s = session
    starve_with_future(s)
    s.roll.model.model.predict.side_effect = ValueError("prediction failed")
    s.executor.finish()
    with pytest.raises(ValueError, match="prediction failed"):
        s.tick(6)
    assert s.roll.model.future is None and s.roll.retired_deadline_ns is None
    assert s.targets() == [1, 2, 3, None]


@pytest.mark.parametrize("finish_offset_ns", [-1, 0, None])
def test_first_control_tick_after_both_handoff_and_deadline(session, finish_offset_ns):
    s = session
    s.complete(0)
    for slot in (1, 2, 3):
        s.tick(slot)
    if finish_offset_ns is not None:
        s.clock.return_value = s.roll.scheduler.query.deadline_ns + finish_offset_ns
        s.complete(40)
    s.tick(12)
    if finish_offset_ns != -1:
        assert s.roll.result.termination_details == "prediction_expired"
        assert s.targets() == [1, 2, 3]
        return
    assert not s.roll.finished and s.roll.state == "RESUMING"
    assert s.targets() == [1, 2, 3, None]
    s.tick(13)
    s.complete(20)
    assert s.build.call_args.args[0] == (s.clock(),) * 3
    s.tick(14)
    assert s.targets() == [1, 2, 3, None, 21]


def test_recovery_confirms_hand_hold_as_soon_as_feedback_recovers(session):
    s = session
    robot = s.roll.robot
    s.complete(0)
    s.tick(1)
    attempts = []

    def hold_hand(**kwargs):
        attempts.append(s.clock())
        robot.hand_feedback_pending = len(attempts) == 1
        return not robot.hand_feedback_pending

    robot.hold_hand.side_effect = hold_hand
    s.tick(4)
    s.tick(5)
    assert s.roll.state == "RESUMING" and s.roll.model.future is None
    assert len(attempts) == 1
    robot.hand_feedback_pending = False
    s.tick(6)
    assert attempts == [
        s.roll.scheduler.started_ns + 4 * s.roll.scheduler.dt_ns,
        s.clock(),
    ]
    s.complete(20)
    assert s.build.call_args.args[0] == (s.clock(),) * 3
    s.tick(7)
    assert s.targets() == [1, None, 21] and s.roll.state == "RUNNING"


@pytest.mark.parametrize("late_result", [False, True])
def test_retired_future_original_deadline_terminates_wait(session, late_result):
    s = session
    deadline = starve_with_future(s)
    s.clock.return_value = deadline - 1
    s.roll.step()
    assert not s.roll.finished
    s.clock.return_value = deadline
    if late_result:
        s.complete(40)
    s.roll.step()
    assert s.roll.result.termination_details == "prediction_expired"
    assert s.targets() == [1, 2, 3, None]
    assert s.roll.model.model.reset_episode.call_count == 1


def test_worker_completes_while_control_is_preempted_at_deadline(session, monkeypatch):
    s = session
    deadline = starve_with_future(s)
    s.clock.return_value = deadline - 1
    poll = s.roll.model.poll

    def poll_then_yield():
        future = poll()
        s.complete(40)
        s.clock.return_value = deadline
        return future

    with monkeypatch.context() as patch:
        patch.setattr(s.roll.model, "poll", poll_then_yield)
        s.roll.step()
    assert not s.roll.finished
    s.tick(11)
    s.complete(20)
    s.tick(12)
    assert s.targets() == [1, 2, 3, None, 21]


def test_mapping_that_crosses_handoff_never_submits_old_action(session):
    s = session
    s.complete(0)
    s.tick(1)
    s.tick(2)
    mapper = s.roll.action_mapper
    map_joint = mapper.map_joint

    def slow_mapping(arm, hand):
        s.clock.return_value += s.roll.scheduler.dt_ns
        return map_joint(arm, hand)

    mapper.map_joint = slow_mapping
    s.tick(3)
    assert s.roll.state == "RESUMING" and s.targets() == [1, 2, None]


@pytest.mark.parametrize("stage, request_slot", [("observation", 3), ("mapping", 2)])
@pytest.mark.parametrize("rollout_setup", [("async", 3, 2)], indirect=True)
def test_async_overrun_within_window_skips_elapsed_action(
    session, monkeypatch, stage, request_slot
):
    s = session
    s.complete(0)
    s.tick(1)
    owner, method = (
        (s.roll.observations, "project")
        if stage == "observation"
        else (s.roll.action_mapper, "map_joint")
    )
    original = getattr(owner, method)

    def slow(*args):
        s.clock.return_value += s.roll.scheduler.dt_ns
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, slow)
        s.tick(2)
    assert s.targets() == [1]
    s.roll.step()  # Still in slot 3.
    assert s.roll.scheduler.query.slot == request_slot
    s.complete(20)
    s.tick(4)
    assert s.targets() == [1, 3, 20 + 4 - request_slot]


@pytest.mark.parametrize("failure", [False, True])
def test_episode_cleanup_reclaims_interrupted_warmup(rollout_setup, failure):
    s = rollout_setup
    roll, worker = s.roll, s.roll.model
    run = PolicySession(roll.runtime, None)
    run.episode, run.model, run.robot = roll, worker, roll.robot
    run.poll_operator = Mock()
    if failure:
        worker.model.warmup.side_effect = ValueError("warmup failed")
    worker.warmup((1,))
    roll.stop("operator input")
    s.executor.finish()
    if failure:
        with pytest.raises(ValueError, match="warmup failed"):
            run.finish_episode()
        assert not worker.warmed_up
    else:
        run.finish_episode()
        assert worker.warmed_up and run.episode is None
    assert worker.future is None
    assert roll.result.termination_reason == "start_cancelled"
    assert roll.snapshot_result().inference_ms["count"] == 0


def test_unconfirmed_first_recovery_action_ends_the_episode(session):
    s = session
    s.complete(0)
    s.tick(1)
    s.tick(4)
    s.tick(5)
    s.complete(20)
    s.roll.robot.send_action.side_effect = HandCommandUnconfirmed(
        "missing hand acknowledgement"
    )
    s.tick(6)
    assert s.roll.result.termination_details == "missing hand acknowledgement"
    assert s.roll.state == "RESUMING"


def test_prediction_timing_includes_conversion_reset_and_inference(session):
    s = session

    def consume(ms, result=None):
        s.clock.return_value += ms * 1_000_000
        return result

    s.build.side_effect = lambda rows: consume(2, rows)
    policy = s.roll.model.model
    policy.reset_episode.side_effect = lambda: consume(3)
    policy.predict.side_effect = lambda rows: consume(5, policy.predict.return_value)
    s.complete(0)
    for slot in (1, 2, 3):
        s.tick(slot)
    s.complete(20)
    assert s.roll.snapshot_result().inference_ms == pytest.approx(
        {"count": 2, "p50": 8.5, "p95": 9.85, "p99": 9.97, "max": 10}
    )


def test_failed_prediction_timing_reaches_session_result(session, tmp_path):
    s = session
    assert s.roll.snapshot_result().inference_ms == {
        "count": 0,
        "p50": None,
        "p95": None,
        "p99": None,
        "max": None,
    }

    def fail(rows):
        s.clock.return_value += 2_000_000
        raise ValueError("invalid model input")

    s.build.side_effect = fail
    s.executor.finish()
    with pytest.raises(ValueError, match="invalid model input"):
        s.tick(1)
    run = PolicySession(s.roll.runtime, None)
    run.output_dir = tmp_path
    run.episodes.append(s.roll.snapshot_result())
    run.save_results()
    saved = json.loads((tmp_path / "session_result.json").read_text())["episodes"][0]
    assert saved["inference_ms"] == {"count": 1, "p50": 2, "p95": 2, "p99": 2, "max": 2}
    assert saved["skipped_slots"] == 0


@pytest.mark.parametrize(
    "excess",
    [
        0,
        MODEL_HAND_ROUNDOFF_RAD,
        MODEL_HAND_ROUNDOFF_RAD * 2,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_hand_limits_at_submission(session, excess):
    s = session
    cfg = s.roll.runtime
    lower, upper = np.asarray(cfg.hand.qpos_min_rad), np.asarray(cfg.hand.qpos_max_rad)
    action = np.zeros((8, 19))
    action[:, 7:] = lower
    action[:, 9] = lower[2] - excess
    action[:, 8] = upper[1] + excess
    # Exercise the real submission boundary, including the order of arm and hand writes.
    from dexmani_real.robot.system import Robot
    robot = Robot(cfg.arm, cfg.hand, motion=s.roll.runtime_state.motion)
    robot.motion.emergency_signal.is_set.return_value = False
    robot.connected = True
    robot.arm = Mock(is_connected=True)
    robot.arm.submit.return_value = s.clock()
    robot.hand = Mock(is_connected=True, feedback_timestamp_ns=s.clock(), last_read_crc_ns=0)
    s.roll.robot.send_action.side_effect = robot.send_action
    s.roll.model.model.predict.return_value = action
    s.executor.finish()
    if not np.isfinite(excess):
        with pytest.raises(ValueError, match="Nonfinite"):
            s.tick(1)
    else:
        s.tick(1)
    if 0 <= excess <= MODEL_HAND_ROUNDOFF_RAD:
        hand = robot.hand.submit.call_args.args[0]
        assert hand[2] == lower[2] and hand[1] == upper[1]
        assert not s.roll.finished
    else:
        robot.arm.submit.assert_not_called()
        robot.hand.submit.assert_not_called()
        if np.isfinite(excess):
            assert s.roll.finished


@pytest.mark.parametrize("actions", [
    np.zeros(19), np.zeros((1, 8, 19)), np.zeros((8, 18)), np.zeros((7, 19)),
    np.full((8, 19), np.nan), np.full((8, 19), np.inf), np.full((8, 19), -np.inf),
    np.full((8, 19), "0"), np.zeros((8, 19), complex), np.zeros((8, 19), bool),
])
def test_invalid_prediction_raises_before_scheduler_or_submission(session, actions):
    s = session
    s.roll.scheduler.receive = Mock()
    s.roll.model.model.predict.return_value = actions
    s.executor.finish()
    with pytest.raises(ValueError, match="shape|numeric|Nonfinite"):
        s.tick(1)
    s.roll.scheduler.receive.assert_not_called()
    s.roll.robot.send_action.assert_not_called()


def test_valid_prediction_preserves_array(session):
    actions = np.ones((8, 19), dtype=np.float64)
    worker = session.roll.model
    worker.model.predict.return_value = actions
    session.executor.finish()
    assert worker.poll().result()[0] is actions


@pytest.mark.parametrize("rollout_setup", [("sync", 8, None)], indirect=True)
def test_two_sync_chunks_bridge_inference_with_only_the_last_arm_target(session):
    s = session
    s.tick(2)
    s.complete(0)
    for slot in range(3, 11):
        s.tick(slot)
        kwargs = s.roll.robot.send_action.call_args.kwargs
        assert kwargs["expires_ns"] == s.roll.scheduler.started_ns + 11 * s.roll.scheduler.dt_ns
        if slot < 10:
            assert kwargs["arm_expires_ns"] == kwargs["expires_ns"]
    s.tick(11)
    assert kwargs["arm_expires_ns"] == s.roll.scheduler.query.deadline_ns
    s.tick(13)
    s.complete(20)
    for slot in range(14, 22):
        s.tick(slot)
    assert s.targets() == [*range(8), *range(20, 28)]
    assert not s.roll.finished


@pytest.mark.parametrize("rollout_setup", [("sync", 2, None)], indirect=True)
def test_unconfirmed_sync_submission_does_not_consume_last_action(session):
    s = session
    s.complete(0)
    s.tick(1)
    plan = s.roll.scheduler.plan
    assert plan.cursor == 1
    s.roll.robot.send_action.side_effect = HandCommandUnconfirmed("missing hand acknowledgement")
    s.tick(2)
    assert plan.cursor == 1 and s.roll.finished
    assert s.roll.result.termination_details == "missing hand acknowledgement"


def test_pending_between_slots_brakes_and_retires_inflight_prediction(session):
    s = session
    s.complete(0)
    for slot in (1, 2, 3):
        s.tick(slot)
    robot = s.roll.robot
    robot.hand_feedback_pending = True
    s.clock.return_value += 1
    s.roll.step()
    assert s.roll.state == "RESUMING" and s.targets() == [1, 2, 3, None]
    assert not s.roll.history and s.roll.scheduler.query is None
    s.complete(40)
    s.tick(4)
    robot.hold_hand.assert_not_called()
    assert s.targets() == [1, 2, 3, None]
    robot.hand_feedback_pending = False
    s.tick(5)
    robot.hold_hand.assert_called_once_with(check_abort=s.roll.check_motion)
    assert s.roll.state == "RESUMING"
    s.complete(20)
    assert s.build.call_args.args[0] == (s.clock(),) * 3
    s.tick(6)
    assert s.targets() == [1, 2, 3, None, 21] and s.roll.state == "RUNNING"


@pytest.mark.parametrize("rollout_setup", [("sync", 1, None)], indirect=True)
def test_last_arm_target_respects_two_second_lease(rollout_setup):
    s = rollout_setup
    scheduler = s.roll.scheduler
    scheduler.dt_ns = 230_000_000
    scheduler.started_ns = s.clock()
    s.tick(0)
    s.complete(0)
    s.tick(1)
    args = s.roll.robot.send_action.call_args.kwargs
    assert args["expires_ns"] == s.clock() + 8 * scheduler.dt_ns
    assert args["arm_expires_ns"] == s.clock() + 2_000_000_000
    s.tick(2)
    assert scheduler.query.deadline_ns == args["arm_expires_ns"]


def test_second_feedback_interruption_discards_resuming_query(session):
    s = session
    robot = s.roll.robot
    robot.hand_feedback_pending = True
    s.roll.step()
    s.complete(0)
    robot.hand_feedback_pending = False
    s.tick(1)
    assert s.roll.state == "RESUMING" and s.roll.scheduler.query is not None
    robot.hand_feedback_pending = True
    s.roll.step()
    s.complete(20)
    assert s.roll.scheduler.query is None
    robot.hand_feedback_pending = False
    s.tick(2)
    s.complete(40)
    s.tick(3)
    assert robot.hold_hand.call_count == 2
    assert s.targets() == [None, 41]


@pytest.mark.parametrize("action_mode", ["eef"])
@pytest.mark.parametrize("offset_ns, mapping_slots", [(-1, 1), (0, 1), (1, 1), (1, 7)])
@pytest.mark.parametrize("rollout_setup", [("sync", 2, None)], indirect=True)
def test_sync_eef_handoff_requires_submission_before_old_goal_expires(session, offset_ns, mapping_slots):
    s = session
    roll, scheduler = s.roll, s.roll.scheduler
    mapper = roll.action_mapper
    mapper.solver.workspace = np.tile([-1, 1], (3, 1))
    mapper.solver.measured_reference.side_effect = np.asarray

    def solve(pose, *args, **kwargs):
        return SimpleNamespace(qpos=np.full(7, pose.p[0]), reason=None, diagnostics=None)

    mapper.solver.solve.side_effect = solve

    s.complete(0)
    s.tick(1)
    s.tick(2)
    assert s.targets() == [0, 1] and scheduler.plan is None
    last_publication = roll.robot.send_action.call_args
    deadline = last_publication.kwargs["arm_expires_ns"]
    s.tick(3)
    assert deadline == scheduler.query.deadline_ns
    s.clock.return_value = deadline - mapping_slots * scheduler.dt_ns - 1
    s.complete(20)

    plans = []

    def slow_ik(*args, **kwargs):
        assert s.clock() < deadline and scheduler.query is None
        plans.append(scheduler.plan)
        s.clock.return_value = deadline + offset_ns
        if mapping_slots > 1:
            # The arm owner already observed the old goal expiring during IK.
            roll.runtime_state.motion.stop_signal.is_set.return_value = True
        return solve(*args, **kwargs)

    mapper.solver.solve.side_effect = slow_ik
    s.clock.return_value += 1
    roll.step()
    plan, = plans
    if offset_ns < 0:
        assert plan.cursor == 1 and s.targets() == [0, 1, 20]
        assert roll.robot.send_action.call_args.kwargs["expires_ns"] == deadline
        mapper.solver.solve.side_effect = solve
        s.clock.return_value = deadline
        roll.step()
        assert s.targets() == [0, 1, 20, 21] and not roll.finished
    else:
        assert plan.cursor == 0 and s.targets() == [0, 1]
        assert roll.robot.send_action.call_args == last_publication
        assert roll.finished and roll.result.termination_details == "prediction_expired"
        roll.runtime_state.motion.stop_signal.set.assert_called()


@pytest.mark.parametrize("rollout_setup", [("sync", 2, None)], indirect=True)
def test_operator_stop_during_sync_mapping_preserves_cancellation(session):
    s = session
    s.complete(0)
    mapper = s.roll.action_mapper
    map_joint = mapper.map_joint

    def interrupt(*args):
        s.clock.return_value = s.roll.scheduler.plan.deadline_ns
        s.roll.runtime_state.motion.operation_current.return_value = False
        s.roll.robot.check_motion_allowed.side_effect = OperationCancelled("operator stop")
        return map_joint(*args)

    mapper.map_joint = interrupt
    with pytest.raises(OperationCancelled, match="operator stop"):
        s.tick(1)
    s.roll.robot.send_action.assert_not_called()
