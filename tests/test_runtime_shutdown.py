import json
import signal
from types import SimpleNamespace
from unittest.mock import Mock

from dexmani_real.config.real import RealConfig
from dexmani_real.deployment.session import PolicySession


def test_interrupted_sensor_stop_reaps_worker_and_saves_session(tmp_path):
    session = PolicySession(RealConfig(), "unused")
    session.output_dir = tmp_path
    interrupt = KeyboardInterrupt("sensor stop interrupted")

    class RunningFlag:
        @property
        def value(self):
            return True

        @value.setter
        def value(self, running):
            assert running is False
            raise interrupt

    session.sensors.channels = SimpleNamespace(is_running=RunningFlag())
    worker = Mock(pid=123, exitcode=None)
    worker.is_alive.side_effect = lambda: worker.exitcode is None
    worker.terminate.side_effect = lambda: setattr(worker, "exitcode", -signal.SIGTERM)
    session.sensors.processes.append(worker)

    assert session.close() == 1
    worker.terminate.assert_called_once_with()
    worker.join.assert_called()
    assert not session.sensors.processes
    result = json.loads((tmp_path / "session_result.json").read_text())
    assert result["emergency_stop_requested"] and result["termination_reason"] == "estop"
    assert result["errors"] == [{
        "stage": "sensor_shutdown", "exception_type": "KeyboardInterrupt", "message": str(interrupt),
    }]
