import stat
import sys
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from fake_xhand import fake_owner

from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import FeedbackUnavailable, HandCommandUnconfirmed
from dexmani_real.robot.xhand.driver import XHand, XHandError
from scripts.tools import control_xhand


class HandConfigTests(unittest.TestCase):
    def test_sdk_device_id_range(self):
        for device_id in (0, 255, np.uint8(42)):
            with self.subTest(device_id=device_id):
                config = HandConfig(device_id=device_id)
                self.assertIs(type(config.device_id), int)
                self.assertEqual(config.device_id, device_id)
        for device_id in (-1, 256, True, False, np.bool_(True), 1.5, np.timedelta64(42, "ns")):
            with self.subTest(device_id=device_id), self.assertRaisesRegex(ValueError, "device_id"):
                HandConfig(device_id=device_id).validate()

    def test_ethercat_requires_an_interface_name_and_serial_accepts_a_path(self):
        HandConfig(comm_type="ethercat", device_name="enp3s0").validate()
        with self.assertRaisesRegex(ValueError, "interface name"):
            HandConfig(comm_type="ethercat", device_name="/dev/ttyUSB0").validate()
        with self.assertRaisesRegex(ValueError, "comm_type"):
            HandConfig(comm_type="unknown", device_name="enp3s0").validate()
        HandConfig(comm_type="serial", device_name="/dev/ttyUSB0").validate()


class XHandDiscoveryTests(unittest.TestCase):
    def test_ethercat_discovery_rejects_empty_and_ambiguous_results(self):
        for interfaces, message in (
            ([], "no EtherCAT interface"),
            (["enp3s0", "enp4s0"], r"multiple EtherCAT interfaces.*hand\.device_name"),
        ):
            with self.subTest(interfaces=interfaces):
                hand = XHand(HandConfig(comm_type="ethercat", device_name=None))
                hand.control = Mock()
                hand.control.enumerate_devices.return_value = interfaces
                with self.assertRaisesRegex(XHandError, message):
                    hand.open_device()
                self.assertEqual(hand.control.method_calls, [call.enumerate_devices("EtherCAT")])

    def test_ethercat_discovery_opens_the_sole_interface(self):
        hand = XHand(HandConfig(comm_type="ethercat", device_name=None, device_id=7))
        hand.control = Mock()
        hand.control.enumerate_devices.return_value = ["enp5s0"]
        hand.control.open_ethercat.return_value.error_code = 0
        self.assertEqual(hand.open_device(), "enp5s0")
        self.assertEqual(hand.control.method_calls, [
            call.enumerate_devices("EtherCAT"), call.open_ethercat("enp5s0"),
        ])

    def test_serial_discovery_requires_a_single_port(self):
        hand = XHand(HandConfig(device_name=None))
        hand.control = Mock()
        hand.control.enumerate_devices.return_value = ["/dev/ttyUSB0", "/dev/ttyUSB1"]
        with self.assertRaisesRegex(XHandError, r"multiple serial ports.*hand\.device_name"):
            hand.open_device()
        hand.control.open_serial.assert_not_called()
        hand.control.enumerate_devices.return_value = ["/dev/ttyUSB1"]
        hand.control.open_serial.return_value.error_code = 0
        with patch("os.stat", return_value=SimpleNamespace(st_mode=stat.S_IFCHR)), patch("os.access", return_value=True):
            self.assertEqual(hand.open_device(), "/dev/ttyUSB1")
        hand.control.enumerate_devices.assert_called_with("RS485")
        hand.control.open_serial.assert_called_once_with("/dev/ttyUSB1", hand.cfg.baudrate)


class XHandConnectTests(unittest.TestCase):
    def setUp(self):
        self.hand = XHand(HandConfig(comm_type="ethercat", device_name="enp7s0", device_id=42), tactile_channels=())
        self.sdk = Mock(spec_set=["XHandControl", "HandCommand_t"])
        self.control = self.sdk.XHandControl.return_value
        self.control.open_ethercat.return_value.error_code = 0
        self.positions = self.hand.cfg.home_qpos_rad + 0.01
        joints = [SimpleNamespace(id=i, position=p, commboard_err=0, jonitboard_err=0)
                  for i, p in enumerate(self.positions)]
        self.control.list_hands_id.return_value = [7, 42]
        self.control.read_state.return_value = SimpleNamespace(error_code=0), SimpleNamespace(finger_state=joints)
        self.sdk.HandCommand_t.return_value = SimpleNamespace(finger_command=[SimpleNamespace() for _ in joints])
        package = SimpleNamespace(xhand_control=self.sdk)
        modules = patch.dict(sys.modules, {"xhand_controller": package})
        modules.start()
        self.addCleanup(modules.stop)

    def test_explicit_interface_then_discovered_id_then_measured_command(self):
        def make_command():
            self.assertFalse(self.hand.is_connected)
            return self.sdk.HandCommand_t.return_value

        self.sdk.HandCommand_t.side_effect = make_command
        sample = self.hand.connect()
        self.sdk.XHandControl.assert_called_once_with()
        self.assertEqual(self.control.method_calls, [
            call.open_ethercat("enp7s0"), call.list_hands_id(), call.read_state(42, True),
        ])
        self.assertTrue(self.hand.is_connected)
        np.testing.assert_array_equal(sample.qpos, self.positions)
        joints = self.hand.command.finger_command
        np.testing.assert_array_equal([joint.position for joint in joints], self.positions)

        self.control.send_command.return_value.error_code = 0
        target = self.hand.cfg.home_qpos_rad
        limits = tuple(range(100, 112))
        self.hand.send_position(target, tor_max=limits, feedback_timestamp_ns=sample.timestamp_ns,
                                deadline_ns=time.monotonic_ns() + 10**9)
        self.control.send_command.assert_called_once_with(42, self.hand.command)
        np.testing.assert_array_equal([joint.position for joint in joints], target)
        self.assertEqual(tuple(joint.tor_max for joint in joints), limits)

    def test_driver_rejects_late_sdk_success_and_keeps_the_real_reply(self):
        sample = self.hand.connect()
        now = sample.timestamp_ns

        def late_reply(device_id, command):
            nonlocal now
            now += 5_000_000
            return SimpleNamespace(error_code=0)

        self.control.send_command.side_effect = late_reply
        with patch("time.monotonic_ns", side_effect=lambda: now), self.assertRaises(HandCommandUnconfirmed):
            self.hand.send_position(self.positions, tor_max=self.hand.cfg.tor_max,
                                    feedback_timestamp_ns=sample.timestamp_ns, deadline_ns=now + 5_000_000)
        self.assertEqual([(w.return_code, w.reply_ns) for w in self.hand.write_slots if w.started_ns], [(0, now)])

    def test_missing_initial_feedback_closes_before_command_initialization(self):
        self.control.list_hands_id.return_value = [42]
        self.control.read_state.return_value = SimpleNamespace(error_code=0), None
        with self.assertRaisesRegex(XHandError, "missing state payload"):
            self.hand.connect()
        self.sdk.HandCommand_t.assert_not_called()
        self.control.close_device.assert_called_once_with()
        self.assertFalse(self.hand.is_connected)
        self.assertIsNone(self.hand.control)

    def test_undiscovered_id_times_out_without_reading_or_initializing(self):
        self.control.list_hands_id.return_value = [7]
        with patch("dexmani_real.robot.xhand.driver.time") as clock:
            clock.monotonic_ns.side_effect = count(0, 100_000_000).__next__
            with self.assertRaisesRegex(XHandError, r"device_id=42.*discovered=\[7\]"):
                self.hand.connect()
        self.control.open_ethercat.assert_called_once_with("enp7s0")
        self.assertTrue(self.control.list_hands_id.called)
        self.control.read_state.assert_not_called()
        self.sdk.HandCommand_t.assert_not_called()
        self.control.close_device.assert_called_once_with()
        self.assertFalse(self.hand.is_connected)
        self.assertIsNone(self.hand.control)


class DiagnosticTests(unittest.TestCase):
    def test_read_only_diagnostic_prints_initial_feedback_without_another_bus_read(self):
        config = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42)
        with (
            fake_owner() as bus,
            patch.object(control_xhand.XHandDiagnostic, "get_state", side_effect=AssertionError("extra active query")),
            patch.object(control_xhand, "configure_logging"),
            patch("resource.setrlimit"),
            patch("signal.signal"),
            redirect_stdout(StringIO()) as stdout,
        ):
            status = control_xhand.run_hardware_session(config, finger_id=5, read_only=True)
        self.assertEqual(status, 0)
        self.assertIn("Initial feedback", stdout.getvalue())
        self.assertIn("serial_number: demo", stdout.getvalue())
        self.assertIn("tactile aggregate (SDK / 255)", stdout.getvalue())
        self.assertEqual(bus.writes.value, 0)
        self.assertEqual(bus.closes.value, 1)

    def test_diagnostic_actions_use_the_feedback_that_authorized_the_write(self):
        config = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42)
        with fake_owner() as bus:
            hand = control_xhand.XHandDiagnostic(config)
            try:
                before_crc = hand.connect()[0]
                bus.mode.value = b"read_crc_once"
                self.assertIsNotNone(hand.get_state())
                with (
                    patch.object(hand, "read_fresh_state", return_value=before_crc),
                    self.assertRaisesRegex(FeedbackUnavailable, "read CRC"),
                ):
                    hand.execute_action(config.home_qpos_rad)
                self.assertEqual(bus.writes.value, 0)
                hand.execute_action(config.home_qpos_rad)
                self.assertTrue(hand.hold_required)
                hand.stop_action()
                self.assertEqual(bus.writes.value, 2)
            finally:
                hand.disconnect()
