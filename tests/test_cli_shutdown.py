"""通过 CLI 与真实后台线程验证超时退出门槛。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("entry,confirmed", [
    ("collect_teleop", True),
    ("run_policy", True),
    ("run_policy", False),
])
def test_cli_exits_only_after_confirmed_shutdown(tmp_path, entry, confirmed):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import runpy; runpy.run_path('tests/test_cli_shutdown.py', run_name='__main__')",
            entry, str(int(confirmed)), str(tmp_path),
        ],
        cwd=root, capture_output=True, text=True, timeout=10, check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "writer entered close" in output
    assert "robot close attempted" in output
    assert ("ordinary Python exit" in output) == (not confirmed)
    staging = tmp_path / ".tmp_episode_001"
    assert str(staging) in output
    assert (staging / "partial").is_file()
    assert not (tmp_path / "episode_001").exists()
    if entry == "run_policy":
        assert "model entered close" in output
        session = json.loads((tmp_path / "session_result.json").read_text())
        assert session["termination_reason"] == "failed"
        [episode] = session["episodes"]
        assert episode["raw"]["status"] == "failed"
        assert episode["raw"]["staging_path"] == str(staging)


def _run_cli(entry, confirmed, output_dir):
    import runpy
    from dataclasses import replace
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dexmani_real.config.deployment import ExecutionConfig
    from dexmani_real.data import recorder as recording
    from dexmani_real.geometry.camera import CameraIntrinsics, CameraSnapshot
    from dexmani_real.runtime.state import RunEndReason

    release = Event()

    class Writer:
        frame_count = 0

        def __init__(self, path, **kwargs):
            self.path = path

        def open(self, metadata):
            (self.path / "partial").touch()

        def append_frame(self, *args):
            self.frame_count += 1

        def finish(self, *args, **kwargs):
            pass

        def close(self):
            print("writer entered close", flush=True)
            release.wait()

    recording.RawWriter = Writer
    recording.RECORDER_STOP_TIMEOUT_S = 0.25

    def capture(state, source):
        assert state.begin_trial(state.motion.cancel_epoch)
        hand = SimpleNamespace(crc_counts={}, tactile_reset_metadata={}, tactile_calibration_metadata={})
        camera = CameraSnapshot(None, CameraIntrinsics(8, 6, 5, 5, 4, 3, "none", (0,) * 5), .001, None)
        recorder = recording.EpisodeRecorder(output_dir, control_hz=20, hand=hand)
        recorder.start(
            task_label="test", collection_source=source, camera_snapshot=camera, effective_parameters={}, episode_index=1,
        )
        recorder.append(object())
        return recorder

    def close_robot():
        print("robot close attempted", flush=True)
        if not confirmed:
            raise OSError("device close unconfirmed")

    robot = Mock(close=Mock(side_effect=close_robot))
    if entry == "run_policy":
        from dexmani_real.deployment import session as deployment
        from dexmani_real.deployment.inference import PolicyWorker
        from dexmani_real.deployment.rollout import Rollout
        from dexmani_real.runtime.observation import ObservationNeeds

        class Model:
            info = SimpleNamespace(n_obs_steps=1, future_steps=4, observation_fields=())

            def close(self):
                print("model entered close", flush=True)
                release.wait()

        class Session(deployment.PolicySession):
            def prepare_resources(self):
                self.output_dir = output_dir
                self.runtime = replace(self.runtime, execution=ExecutionConfig(control_dt_s=.05, action_steps=1))
                self.model = PolicyWorker(Model, build_observation=None)
                self.model.load()
                self.info = self.model.future.result(timeout=2)
                self.model.poll()

            def start_devices(self):
                self.robot, self.keyboard, self.sensors = robot, Mock(), Mock()

            def run_control_loop(self):
                state = self.runtime_state
                episode = self.episode = Rollout(
                    state, self.runtime, self.info, episode_cancel_epoch=state.motion.cancel_epoch,
                    robot=self.robot, sensors=self.sensors, observations=SimpleNamespace(needs=ObservationNeeds()),
                    action_mapper=None, model=self.model, max_duration_s=None,
                    index=1, output_dir=output_dir, record_raw=True, effective_parameters={},
                )
                episode.recording.recorder = capture(state, "policy_rollout")
                self.episodes.append(episode.result)
                episode.stop("quit", run_end_reason=RunEndReason.QUIT)
                state.motion.request_quit()

        deployment.PolicySession = Session
        deployment.MODEL_SHUTDOWN_TIMEOUT_S = 0.25
        args = ["unused", "--record-raw", "--output", str(output_dir)]
    else:
        from dexmani_real.teleop import run as teleop

        def run_loop(loop):
            state = loop.runtime_state
            loop.episode_cancel_epoch = state.motion.cancel_epoch
            loop.recording.recorder = capture(state, "teleop")
            loop.request_episode_end("quit", run_end_reason=RunEndReason.QUIT)
            state.motion.request_quit()

        teleop.TeleopLoop.run = run_loop
        teleop.load_vr_transform = Mock()
        teleop.ActionMapper = Mock()
        teleop.VRController = Mock()
        teleop.SensorChannels = Mock()
        teleop.SensorWorkers = Mock()
        teleop.Keyboard = Mock(return_value=Mock(bindings={}))
        teleop.AudioFeedback = Mock()
        teleop.Robot = Mock(return_value=robot)
        teleop.initialize_teleop = Mock()
        # 用无硬件配置启动会话，在控制循环替身中安装正在录制的线程。
        from dexmani_real.config import real

        runtime = real.RealConfig()
        real.load_config = Mock(return_value=replace(runtime, hand=replace(runtime.hand, enabled=False)))
        args = ["--no-record"]

    script = f"scripts/{entry}.py"
    sys.argv = [script, *args]
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        print("ordinary Python exit", flush=True)
        raise
    finally:
        release.set()


if __name__ == "__main__":
    _run_cli(sys.argv[1], bool(int(sys.argv[2])), Path(sys.argv[3]))
