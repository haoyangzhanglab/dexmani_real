import time
from types import SimpleNamespace

import numpy as np
import pytest

from dexmani_real.configs.xhand import HandConfig
from dexmani_real.devices.authority import MotionAuthority
from dexmani_real.devices.hand import feedback, xhand
from dexmani_real.devices.hand.controller import HandController
from dexmani_real.devices.hand.process import XHandProcess
from dexmani_real.geometry.robot_model import XHAND_DISTAL_JOINT_IDS


@pytest.fixture
def hand(monkeypatch):
    cfg = HandConfig()
    parent = XHandProcess(cfg, motion=MotionAuthority(), strict_crc=True)
    sdk = xhand.XHand(cfg, tactile_channels=feedback.TACTILE_CHANNELS, io=parent.io)
    joints = [
        SimpleNamespace(id=i, position=q, commboard_err=0, jonitboard_err=0, tipboard_err=0)
        for i, q in enumerate(cfg.home_qpos_rad)
    ]
    sensor = SimpleNamespace(
        calc_force=SimpleNamespace(fx=1, fy=0, fz=0), raw_force=[SimpleNamespace(fx=2, fy=0, fz=0)] * 120
    )
    state = SimpleNamespace(finger_state=joints[::-1], sensor_data=[sensor] * len(XHAND_DISTAL_JOINT_IDS))
    reply = SimpleNamespace(error_code=0, error_message="")
    sdk.control = SimpleNamespace(read_state=lambda *_: (reply, state), reset_sensor=lambda *_: reply)
    sdk.command = object()
    clock = SimpleNamespace(now=1_000_000)

    def advance(seconds):
        clock.now += max(1, round(seconds * 1e9))

    monkeypatch.setattr(
        xhand, "time", SimpleNamespace(monotonic_ns=lambda: clock.now, time_ns=lambda: 123, sleep=advance)
    )
    try:
        yield sdk, sensor, joints[XHAND_DISTAL_JOINT_IDS[0]], clock
    finally:
        parent.disconnect()


def test_feedback_retains_only_invalid_finger_and_channel(hand):
    sdk, sensor, thumb, clock = hand
    controller = HandController(sdk)
    sensor.calc_force.fx = 51
    controller.read()
    clock.now = 34_000_000
    thumb.tipboard_err = 200  # 拇指合力不可读，分布力仍然有效。
    sensor.calc_force.fx = 0
    controller.read()
    frame = sdk.io.feedback.latest_row()[0]
    np.testing.assert_array_equal(frame["qpos"], sdk.cfg.home_qpos_rad)
    np.testing.assert_allclose(frame["tactile_aggregate"][:, 0], [0.2, 0, 0, 0, 0])
    np.testing.assert_array_equal(frame["tactile_aggregate_timestamp_ns"], [1_000_000] + [clock.now] * 4)
    np.testing.assert_array_equal(frame["tactile_dense_timestamp_ns"], clock.now)

    thumb.tipboard_err = 0
    before_calibration = clock.now
    assert controller.handle_request("calibrate", time.monotonic_ns() + 1_000_000_000, {})
    cleared = sdk.io.feedback.latest_row()[0]
    assert cleared["timestamp_ns"] == frame["timestamp_ns"] == before_calibration
    np.testing.assert_array_equal(cleared["qpos"], frame["qpos"])
    for channel in feedback.TACTILE_CHANNELS:
        assert np.isnan(cleared[f"tactile_{channel}"]).all()
        assert not cleared[f"tactile_{channel}_timestamp_ns"].any()


def test_recalibration_failure_before_and_after_sensor_reset(hand):
    sdk, sensor, _, _ = hand
    assert sdk.calibrate_tactile(cancel_requested=lambda: False)
    original = sdk.tactile_metadata["tactile_calibration"]
    assert original["calibrated"] and original["bias_applied"]
    state = sdk.get_state()
    assert state is not None
    for sample in state.tactile.values():
        np.testing.assert_array_equal(sample.values, 0)

    sensor.calc_force.fx = 51
    assert not sdk.calibrate_tactile(cancel_requested=lambda: False)
    assert feedback.tactile_calibration_flags(sdk.tactile_metadata) == {"calibrated": False, "bias_applied": True}
    sensor.calc_force.fx = 1
    sdk.control.reset_sensor = lambda *_: SimpleNamespace(
        error_code=feedback.COMMUNICATION_CRC_ERROR_CODE, error_message="CRC"
    )
    assert not sdk.calibrate_tactile(cancel_requested=lambda: False)
    assert feedback.tactile_calibration_flags(sdk.tactile_metadata) == {"calibrated": False, "bias_applied": False}
    assert sdk.tactile_metadata["tactile_calibration"]["bias_sdk"] == original["bias_sdk"]
    state = sdk.get_state()
    assert state is not None
    np.testing.assert_array_equal(state.tactile["aggregate"].values[:, 0], 1)
