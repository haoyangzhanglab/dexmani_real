import unittest
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.control.actions import ActionResult
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.dagger import DaggerRollout
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import HOLD_REFRESH_S
from dexmani_real.deployment.scheduler import ActionScheduler
from dexmani_real.robot.commands import FeedbackUnavailable, HandCommandUnconfirmed
from dexmani_real.runtime.observation import Observation, ObservationNeeds


class DaggerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.velocity = 0.0
        self.feedback_age_ns = 0
        self.hoi_visible = False
        for target, callback in (("time.monotonic_ns", lambda: self.now),
                                 ("dexmani_real.deployment.dagger.read_observation", self.observation)):
            patched = patch(target, side_effect=callback)
            patched.start()
            self.addCleanup(patched.stop)

        runtime = RealConfig(execution=ExecutionConfig(control_dt_s=0.05, action_steps=4))
        robot = Mock(hand_feedback_pending=False)
        robot.read_state.side_effect = self.observation
        def submit(command, **kwargs):
            return Mock(stage="complete", command=command, arm_published_ns=self.now, action_timing=(self.now, self.now + 3))

        robot.send_action.side_effect = submit
        controller = Mock(config=runtime.teleop)
        controller.hand_retargeter.anchor_step.return_value = np.zeros(12)
        controller.compute_target.return_value.action = ActionResult(np.zeros(7), np.zeros(12))
        mapper = Mock(hand_enabled=False)
        mapper.map_joint.side_effect = ActionResult
        self.model = Mock(spec=PolicyWorker, future=None)
        self.model.poll.side_effect = lambda: PolicyWorker.poll(self.model)
        self.model.predict.side_effect = self.start_prediction
        self.rollout = DaggerRollout(
            Mock(), runtime, SimpleNamespace(n_obs_steps=3, future_steps=64, action_mode="joint"),
            episode_cancel_epoch=0, robot=robot, observations=Mock(needs=ObservationNeeds()),
            sensors=Mock(), action_mapper=mapper, model=self.model, max_duration_s=None, index=1,
            output_dir=None, record_raw=True, effective_parameters={}, controller=controller,
        )
        self.rollout.runtime_state.motion.stop_signal.is_set.return_value = False
        self.rollout.recording.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
        self.rollout.sensors.channels.vr_connection_epoch.value = 1
        self.rollout.scheduler.started_ns = self.now
        self.rollout.read_observations = lambda **kwargs: (self.observation(),) * 2
        self.rollout.observations.project.side_effect = lambda row: row.control_timestamp_ns

    def observation(self, *args, **kwargs):
        stamp = self.now - self.feedback_age_ns
        arm = {"timestamp_ns": [stamp], "qpos": np.zeros((1, 7)), "qvel": np.full((1, 7), self.velocity)}
        vr = dict.fromkeys(
            ("sequence_id", "wrist_sequence_id", "landmarks_sequence_id", "recv_ts_ns",
             "wrist_recv_ts_ns", "landmarks_recv_ts_ns"), self.now,
        )
        vr.update(connection_epoch=1, wrist_pos=np.zeros(3), wrist_quat_wxyz=np.array([1, 0, 0, 0]),
                  landmarks=np.zeros((21, 3)))
        return Observation(arm, {"timestamp_ns": [stamp]}, {"timestamp_ns": self.now}, vr, None,
                           observation_timestamp_ns=self.now, control_timestamp_ns=self.now,
                           hoi={"timestamp_ns": self.now} if self.hoi_visible else None)

    def start_prediction(self, rows, *, reset_episode, durations_ns):
        self.assertIsNone(self.model.future)
        self.model.future = Future()

    def moving_hand_observation(self, *args, **kwargs):
        row = self.observation()
        row.vr["connection_epoch"] = self.rollout.sensors.channels.vr_connection_epoch.value
        row.vr["landmarks"][0, 0] = self.now * 1e-12
        return row

    def tick(self, slots=1):
        self.now += slots * self.rollout.scheduler.dt_ns
        self.rollout.step()

    def test_takeover_and_slow_return_prediction_survive_hold_renewal(self):
        roll = self.rollout
        roll.step()
        old_query = roll.scheduler.query
        retired = self.model.future
        roll.toggle()
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        self.assertIsNone(roll.scheduler.query)
        for _ in range(12):
            self.tick()
            if roll.phase == "EXPERT":
                break
        self.assertEqual(roll.phase, "EXPERT")
        self.assertFalse(roll.recording.recorder.queue.empty())
        self.assertTrue(roll.arm_standstill.stable_since(self.now))

        roll.toggle()
        first_hold = roll.hold_ns
        self.assertEqual(first_hold, self.now)
        self.assertFalse(roll.arm_standstill.stable_since(self.now))
        self.tick(slots=3)
        self.assertEqual(roll.result.skipped_slots, 2)
        for _ in range(8):
            self.tick()
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.assertTrue(roll.arm_standstill.stable_since(self.now))
        self.assertIs(self.model.future, retired)
        self.assertIsNone(roll.scheduler.query)
        retired.set_result((np.zeros((64, 19)), self.now))
        self.tick()
        query = roll.scheduler.query
        self.assertIsNotNone(query)
        self.assertIsNone(old_query.result)
        self.assertIsNone(query.result)
        self.model.predict.assert_called_with((self.now,) * roll.policy_info.n_obs_steps,
                                              reset_episode=True, durations_ns=roll.prediction_durations_ns)

        started = self.now
        next_hold = roll.next_hold_ns
        roll.robot.send_action.reset_mock()
        roll.robot.hold_hand.reset_mock()
        while self.now - started <= HOLD_REFRESH_S * 1e9:
            self.tick()
        self.assertEqual(roll.hold_ns, first_hold)
        self.assertGreater(roll.next_hold_ns, next_hold)
        self.assertTrue(roll.arm_standstill.stable_since(started))
        self.assertEqual(roll.state, "RESUMING")
        self.assertIs(roll.scheduler.query, query)
        roll.robot.hold_hand.assert_called_once_with(check_abort=roll.check_motion)
        self.assertEqual(roll.robot.send_action.call_count, 1)
        self.assertTrue(roll.robot.send_action.call_args.args[0].arm_hold)

        self.model.future.set_result((np.ones((64, 19)), self.now))
        self.tick()
        self.assertEqual(roll.state, "RUNNING")
        self.assertIsNone(roll.hold_ns)
        command = roll.robot.send_action.call_args.args[0]
        np.testing.assert_array_equal(command.arm_qpos, np.ones(7))
        np.testing.assert_array_equal(command.hand_qpos, np.ones(12))

    def test_expert_crc_brakes_then_reanchors_after_confirmed_hold(self):
        roll = self.rollout
        roll.toggle()
        for _ in range(12):
            self.tick()
            if roll.phase == "EXPERT":
                break
        self.assertEqual(roll.phase, "EXPERT")
        roll.robot.hold_hand.reset_mock()
        roll.robot.send_action.reset_mock()
        roll.robot.hand_feedback_pending = True
        roll.step()  # Fault observed between expert control slots.
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        self.tick()
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        self.assertIsNone(roll.hold_ns)
        roll.robot.hold_hand.assert_not_called()
        self.assertEqual(roll.robot.send_action.call_count, 1)
        self.assertTrue(roll.robot.send_action.call_args.args[0].arm_hold)
        self.assertTrue(roll._recorder.pending_segment_start)
        roll.robot.hand_feedback_pending = False
        self.tick()
        roll.robot.hold_hand.assert_called_once_with(check_abort=roll.check_motion)
        self.assertEqual(roll.hold_ns, self.now)
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")

        with patch("dexmani_real.deployment.dagger.read_observation", side_effect=self.moving_hand_observation):
            for _ in range(12):
                self.tick()
                if roll.phase == "EXPERT":
                    break
        self.assertEqual(roll.phase, "EXPERT")
        self.assertEqual(roll.robot.send_action.call_count, 2)
        self.assertFalse(roll.robot.send_action.call_args.args[0].arm_hold)

    def test_unconfirmed_hand_hold_blocks_return(self):
        self.rollout.robot.hold_hand.return_value = False
        with self.assertRaisesRegex(FeedbackUnavailable, "hold not confirmed"):
            self.rollout._begin_return()
        self.assertIsNone(self.rollout.hold_ns)
        self.model.predict.assert_not_called()

    def start_async_prefetch(self, horizon):
        roll = self.rollout
        execution = replace(
            roll.runtime.execution, mode="async", action_steps=2, prefetch_steps=1
        )
        roll.runtime = replace(roll.runtime, execution=execution)
        roll.policy_info.future_steps = horizon
        roll.scheduler = ActionScheduler(execution, horizon)
        roll.scheduler.started_ns = self.now
        roll.step()
        self.model.future.set_result((np.ones((horizon, 19)), self.now))
        self.tick()
        self.tick()
        return roll.scheduler.query

    def test_takeover_during_async_starvation_and_toggle_during_return(self):
        roll = self.rollout
        query = self.start_async_prefetch(64)
        retired = self.model.future
        self.tick()
        self.assertEqual((roll.phase, roll.state), ("POLICY", "RESUMING"))
        for _ in range(20):
            self.tick()
        self.assertEqual(roll.robot.hold_hand.call_count, 2)
        self.assertIs(self.model.future, retired)
        self.assertFalse(roll.history)
        roll.toggle()
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        self.assertEqual(roll.retired_deadline_ns, query.deadline_ns)
        for _ in range(12):
            self.tick()
            if roll.phase == "EXPERT":
                break
        self.assertEqual(roll.phase, "EXPERT")
        self.assertIs(self.model.future, retired)
        roll.toggle()
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.assertEqual(roll.retired_deadline_ns, query.deadline_ns)
        held = roll.robot.send_action.call_count
        roll.toggle()
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.assertEqual(roll.robot.send_action.call_count, held)
        while self.now + roll.scheduler.dt_ns < query.deadline_ns:
            self.tick()
        self.assertFalse(roll.finished)
        self.assertIs(self.model.future, retired)
        self.assertTrue(roll.arm_standstill.stable_since(self.now))
        self.now = query.deadline_ns
        retired.set_result((np.zeros((64, 19)), self.now))
        roll.step()
        self.assertEqual(roll.result.termination_details, "prediction_expired")
        self.assertEqual(roll.phase, "RETURN_PENDING")

    def return_after_prefetch_deadline(self, finish_offset_ns):
        roll = self.rollout
        deadline = self.start_async_prefetch(8).deadline_ns
        retired = self.model.future
        self.model.poll.reset_mock()
        roll.toggle()
        self.assertEqual(roll.retired_deadline_ns, deadline)
        self.assertIsNone(roll.scheduler.query)
        if finish_offset_ns is not None:
            self.now = deadline + finish_offset_ns
            retired.set_result((np.full((8, 19), 2.0), self.now))
        self.now = deadline + 1
        roll.step()
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        for _ in range(10):
            self.tick()
        self.assertFalse(roll.finished)
        self.assertEqual(roll.phase, "EXPERT")
        self.model.poll.assert_not_called()
        self.assertIs(self.model.future, retired)
        roll.toggle()
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.assertEqual(roll.retired_deadline_ns, deadline)
        roll.robot.send_action.reset_mock()
        roll.step()
        roll.robot.send_action.assert_not_called()
        self.assertEqual(self.model.predict.call_count, 2)

    def test_return_discards_prefetch_finished_before_deadline(self):
        self.return_after_prefetch_deadline(-1)
        roll = self.rollout
        self.assertIsNone(roll.retired_deadline_ns)
        self.assertIsNone(self.model.future)
        for _ in range(10):
            self.tick()
            if self.model.future is not None:
                break
        self.assertEqual(roll.state, "RESUMING")
        self.model.predict.assert_called_with(
            (self.now,) * roll.policy_info.n_obs_steps,
            reset_episode=True,
            durations_ns=roll.prediction_durations_ns,
        )
        self.model.future.set_result((np.ones((8, 19)), self.now))
        self.tick()
        self.assertEqual(roll.state, "RUNNING")
        command = roll.robot.send_action.call_args.args[0]
        np.testing.assert_array_equal(command.arm_qpos, np.ones(7))
        np.testing.assert_array_equal(command.hand_qpos, np.ones(12))

    def test_return_rejects_prefetch_finished_after_deadline(self):
        self.return_after_prefetch_deadline(1)
        self.assertEqual(self.rollout.result.termination_details, "prediction_expired")

    def test_return_expires_unfinished_prefetch(self):
        self.return_after_prefetch_deadline(None)
        self.assertEqual(self.rollout.result.termination_details, "prediction_expired")

    def test_takeover_with_already_collected_prefetch(self):
        roll = self.rollout
        query = self.start_async_prefetch(8)
        self.model.future.set_result((np.zeros((8, 19)), self.now))
        roll.step()
        self.assertIsNotNone(query.result)
        self.assertIsNone(self.model.future)
        roll.toggle()
        self.assertIsNone(roll.retired_deadline_ns)
        for _ in range(10):
            self.tick()
        self.assertEqual(roll.phase, "EXPERT")
        roll.toggle()
        for _ in range(10):
            self.tick()
        self.assertEqual(roll.state, "RESUMING")
        self.assertTrue(self.model.predict.call_args.kwargs["reset_episode"])
        self.model.future.set_result((np.ones((8, 19)), self.now))
        self.tick()
        self.assertEqual(roll.state, "RUNNING")

    def test_unconfirmed_renewal_fails_before_recovery_can_continue(self):
        roll = self.rollout
        roll._begin_return()
        first_hold = roll.hold_ns
        self.now = roll.next_hold_ns
        roll.robot.hold_hand.return_value = False
        with self.assertRaisesRegex(FeedbackUnavailable, "hold not confirmed"):
            roll.step()
        self.assertEqual(roll.hold_ns, first_hold)
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.model.predict.assert_not_called()

    def ready_prediction(self):
        self.rollout._begin_return()
        for _ in range(10):
            self.tick()
        self.assertEqual(self.rollout.state, "RESUMING")
        self.model.future.set_result((np.ones((64, 19)), self.now))
        self.rollout.robot.send_action.reset_mock()

    @patch("dexmani_real.deployment.rollout.check_hoi_status", return_value=[])
    def test_hoi_interruption_requires_a_fresh_settled_handover(self, hoi_status):
        roll = self.rollout
        roll.observations.needs = ObservationNeeds(hoi=True)
        self.hoi_visible = True
        self.ready_prediction()
        retired_query = roll.scheduler.query
        self.hoi_visible = False
        hoi_status.return_value = ["hoi_unavailable"]
        self.tick()
        self.assertEqual(roll.state, "HOI_HOLD")
        self.assertIsNone(roll.scheduler.query)
        self.assertIsNone(retired_query.result)
        self.hoi_visible = True
        hoi_status.return_value = []
        self.velocity = 1.0
        roll.robot.hold_hand.reset_mock()
        for _ in range(4):
            self.tick()
        roll.robot.hold_hand.assert_called_once_with(check_abort=roll.check_motion)
        self.assertIsNone(roll.scheduler.query)
        self.assertEqual(roll.phase, "RETURN_PENDING")
        self.velocity = 0.0
        for _ in range(10):
            self.tick()
        self.assertIsNotNone(roll.scheduler.query)
        self.assertTrue(self.model.predict.call_args.kwargs["reset_episode"])
        self.model.future.set_result((np.ones((64, 19)), self.now))
        self.tick()
        self.assertEqual(roll.state, "RUNNING")

    def test_expert_submission_is_recorded_if_controller_commit_fails(self):
        roll = self.rollout
        roll.toggle()
        roll.controller.commit.side_effect = RuntimeError("controller commit failed")
        with self.assertRaisesRegex(RuntimeError, "controller commit failed"):
            for _ in range(12):
                self.tick()
        row, command, segment_start, timing = roll.recording.recorder.queue.get_nowait()
        self.assertEqual(row.control_timestamp_ns, self.now)
        self.assertEqual(timing, (self.now, self.now + 3))
        self.assertIs(command, roll.robot.send_action.call_args.args[0])
        self.assertTrue(segment_start)

    def test_disconnect_during_final_standstill_read_rejects_first_expert_target(self):
        roll = self.rollout
        epoch = roll.sensors.channels.vr_connection_epoch

        def read_state():
            if roll.controller.compute_target.called:
                epoch.value = 2
            return self.observation()

        roll.robot.read_state.side_effect = read_state
        roll.toggle()
        for _ in range(12):
            self.tick()
            if epoch.value == 2:
                break

        roll.controller.compute_target.assert_called_once()
        self.assertEqual(roll.phase, "TAKEOVER_PENDING")
        self.assertEqual(roll.vr_epoch, epoch.value)
        self.assertIsNone(roll.previous_vr)
        self.assertTrue(all(call.args[0].arm_hold for call in roll.robot.send_action.call_args_list))
        roll.controller.commit.assert_not_called()
        self.assertTrue(roll.recording.recorder.queue.empty())

        self.tick()  # The ring still returns an epoch-1 frame.
        self.assertFalse(roll.recovery_wrist_times)
        roll.controller.compute_target.assert_called_once()
        with patch("dexmani_real.deployment.dagger.read_observation", side_effect=self.moving_hand_observation):
            for _ in range(12):
                self.tick()
                if roll.phase == "EXPERT":
                    break
        self.assertEqual(roll.phase, "EXPERT")
        row, command, start, _ = roll.recording.recorder.queue.get_nowait()
        self.assertTrue(start)
        self.assertFalse(command.arm_hold)
        self.assertEqual(row.vr["connection_epoch"], epoch.value)

    def test_unconfirmed_expert_target_never_enters_raw_recorder(self):
        roll = self.rollout
        roll.toggle()
        roll.robot.send_action.side_effect = HandCommandUnconfirmed("SDK write acknowledgement missing")
        with self.assertRaises(HandCommandUnconfirmed):
            for _ in range(12):
                self.tick()
        self.assertIsNotNone(roll.robot.send_action.call_args.args[0].hand_qpos)
        self.assertTrue(roll.recording.recorder.queue.empty())
        roll.controller.commit.assert_not_called()

    def test_motion_detected_after_mapping_restarts_hold(self):
        self.ready_prediction()

        def map_while_arm_moves(arm, hand):
            self.velocity = 1.0
            return ActionResult(arm, hand)

        self.rollout.action_mapper.map_joint.side_effect = map_while_arm_moves
        self.tick()
        self.assertEqual(self.rollout.phase, "RETURN_PENDING")
        self.assertEqual(self.rollout.hold_ns, self.now)
        self.assertTrue(self.rollout.scheduler.reset_pending)
        self.assertIsNone(self.rollout.scheduler.plan)
        self.assertEqual(self.rollout.robot.send_action.call_count, 1)
        self.assertTrue(self.rollout.robot.send_action.call_args.args[0].arm_hold)

    def test_stale_feedback_after_mapping_blocks_submission(self):
        self.ready_prediction()

        def map_with_stale_feedback(arm, hand):
            self.feedback_age_ns = 1_000_000_000
            return ActionResult(arm, hand)

        self.rollout.action_mapper.map_joint.side_effect = map_with_stale_feedback
        with self.assertRaisesRegex(FeedbackUnavailable, "arm_feedback_stale"):
            self.tick()
        self.rollout.robot.send_action.assert_not_called()
