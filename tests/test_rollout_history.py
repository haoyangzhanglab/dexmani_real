import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dexmani_real.config.deployment import ExecutionConfig
from dexmani_real.config.real import RealConfig
from dexmani_real.data.recorder import EpisodeRecorder
from dexmani_real.deployment.inference import PolicyWorker
from dexmani_real.deployment.rollout import Rollout
from dexmani_real.deployment.scheduler import ActionChunk, Prediction
from dexmani_real.robot.commands import RobotCommand
from dexmani_real.runtime.observation import ObservationNeeds


class RolloutHistoryTests(unittest.TestCase):
    def setUp(self):
        self.clock = Mock(return_value=1_000_000_000)
        patched = patch("time.monotonic_ns", self.clock)
        patched.start()
        self.addCleanup(patched.stop)
        execution = ExecutionConfig(control_dt_s=0.05, action_steps=8, mode="rtc", prefetch_steps=1)
        self.rollout = Rollout(
            Mock(), RealConfig(execution=execution), SimpleNamespace(n_obs_steps=3, future_steps=16),
            episode_cancel_epoch=0, robot=Mock(hand_feedback_pending=False),
            observations=Mock(needs=ObservationNeeds()), sensors=Mock(), action_mapper=Mock(),
            model=Mock(spec=PolicyWorker, future=None), max_duration_s=None, index=1, output_dir=None, record_raw=False,
            effective_parameters={},
        )
        self.rollout.runtime_state.motion.stop_signal.is_set.return_value = False
        self.scheduler = self.rollout.scheduler
        self.scheduler.started_ns = self.clock()

    def test_only_skips_clear_history_and_next_sample_pads_it(self):
        rollout, scheduler = self.rollout, self.scheduler
        rollout.history.extend(["a", "b", "c"])
        deadline = self.clock() + 16 * scheduler.dt_ns
        plan = ActionChunk(np.zeros((8, 19)), anchor_slot=0, cursor=2, deadline_ns=deadline)
        query = Prediction(slot=0, handoff_slot=8, deadline_ns=deadline, request_cursor=2)
        scheduler.plan = plan
        scheduler.accept_request(query)

        self.assertEqual(rollout._advance_control_slot(), 0)
        self.assertIsNone(rollout._advance_control_slot())
        self.assertEqual(list(rollout.history), ["a", "b", "c"])
        for elapsed_slots in (3, 2):
            self.clock.return_value += elapsed_slots * scheduler.dt_ns
            self.assertEqual(rollout._advance_control_slot(), elapsed_slots - 1)
            self.assertFalse(rollout.history)
            rollout.observations.project.return_value = elapsed_slots
            self.assertTrue(rollout.update_history(object()))
            self.assertEqual(list(rollout.history), [elapsed_slots] * rollout.policy_info.n_obs_steps)
        self.assertEqual(rollout.result.skipped_slots, 3)
        self.assertIs(scheduler.plan, plan)
        self.assertEqual(plan.cursor, 2)
        self.assertIs(scheduler.query, query)
        self.assertFalse(scheduler.reset_pending)
        self.assertEqual(rollout.model.mock_calls, [])

    def start_hoi_hold_with_prediction(self):
        rollout = self.rollout
        self.scheduler.advance(self.clock())
        query = self.scheduler.select(self.clock()).request
        self.scheduler.accept_request(query)
        old_future = rollout.model.future = Future()
        rollout.model.poll.side_effect = lambda: PolicyWorker.poll(rollout.model)
        rollout.observations.needs = ObservationNeeds(hoi=True)
        rollout._submit_arm_hold = Mock(return_value=self.clock())
        rollout._enter_hoi_hold()
        row = SimpleNamespace(hoi=None)
        rollout.sample_observation = Mock(return_value=(row, row))
        return row, query, old_future

    def test_hoi_hold_waits_for_valid_input_and_retired_future_across_skip(self):
        rollout = self.rollout
        row, _, old_future = self.start_hoi_hold_with_prediction()
        self.clock.return_value += 3 * self.scheduler.dt_ns
        rollout.step()
        self.assertEqual(rollout.result.skipped_slots, 2)
        self.assertEqual(rollout.state, "HOI_HOLD")
        row.hoi = {"timestamp_ns": self.clock()}
        rollout.step()
        self.assertEqual(rollout.state, "HOI_HOLD")
        old_future.set_result((np.ones((16, 19)), self.clock()))
        rollout.step()
        self.assertEqual(rollout.state, "RESUMING")
        self.assertFalse(rollout.history)
        self.assertTrue(self.scheduler.reset_pending)
        rollout.model.predict.assert_not_called()

    def test_hoi_recovery_cannot_resume_an_expired_prediction(self):
        roll = self.rollout
        row, query, future = self.start_hoi_hold_with_prediction()
        self.clock.return_value = query.deadline_ns
        row.hoi = {"timestamp_ns": self.clock()}
        future.set_result((np.ones((16, 19)), self.clock()))
        roll.step()
        self.assertEqual(roll.result.termination_details, "prediction_expired")
        self.assertEqual(roll.state, "HOI_HOLD")
        roll.model.predict.assert_not_called()

    def test_skipped_slot_starts_raw_segment_on_next_submission(self):
        roll = self.rollout
        recorder = roll.recording.recorder = EpisodeRecorder(".", control_hz=20, hand=None)
        command = RobotCommand(np.zeros(7), np.zeros(12))
        def sample():
            row = SimpleNamespace(observation_timestamp_ns=self.clock(), camera={"timestamp_ns": self.clock()})
            return row, row

        roll.sample_observation = sample
        roll.prepare_command = Mock(return_value=(command, None))
        roll.model.poll.return_value = None
        roll.robot.last_submission = Mock(stage="complete", command=command,
                                         action_timing=(self.clock() + 11, self.clock() + 13))
        recorder.append(sample()[0], roll.robot.last_submission)
        recorder.queue.get_nowait()

        self.clock.return_value += 3 * self.scheduler.dt_ns
        roll.step()
        self.assertIsNotNone(self.scheduler.query)
        self.assertTrue(recorder.queue.empty())
        self.scheduler.receive(np.zeros((16, 19)), self.clock())
        self.clock.return_value += self.scheduler.dt_ns
        roll.robot.send_action.return_value = self.clock() + 1
        roll.robot.last_submission.action_timing = (self.clock() + 1, self.clock() + 3)
        roll.step()
        row, submitted, segment_start, timing = recorder.queue.get_nowait()
        self.assertEqual(row.observation_timestamp_ns, self.clock())
        self.assertEqual(timing, (self.clock() + 1, self.clock() + 3))
        self.assertIs(submitted, command)
        self.assertTrue(segment_start)
