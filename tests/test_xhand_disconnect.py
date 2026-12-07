import unittest
from unittest.mock import Mock, call, patch

from fake_xhand import fake_owner

from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import RobotError
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xhand.driver import XHand
from dexmani_real.robot.xhand.process import XHandProcess
from dexmani_real.runtime.state import MotionAuthority


class XHandDisconnectTests(unittest.TestCase):
    def test_disconnect_closes_once_without_other_sdk_calls_or_sleep(self):
        for comm_type in ("ethercat", "serial"):
            with self.subTest(comm_type=comm_type):
                hand = XHand(HandConfig(comm_type=comm_type, device_name=None))
                hand.command = object()
                hand.control = sdk = Mock(spec_set=["close_device"])
                with patch("dexmani_real.robot.xhand.driver.time.sleep") as sleep:
                    hand.disconnect()
                    hand.disconnect()
                self.assertEqual(sdk.method_calls, [call.close_device()])
                sleep.assert_not_called()
                self.assertFalse(hand.is_connected)
                self.assertIsNone(hand.command)
                self.assertIsNone(hand.control)

    def test_driver_close_failure_revokes_commands_and_retains_handle_for_cleanup(self):
        hand = XHand(HandConfig())
        hand.command = object()
        sdk = hand.control = Mock(spec_set=["close_device"])
        sdk.close_device.side_effect = [OSError("close failed"), None]
        with self.assertRaisesRegex(OSError, "close failed"):
            hand.disconnect()
        self.assertIs(hand.control, sdk)
        self.assertFalse(hand.is_connected)
        with self.assertRaises(RobotError):
            hand.get_state()
        with self.assertRaisesRegex(RuntimeError, "still owns"):
            hand.connect()
        hand.disconnect()
        self.assertIsNone(hand.control)
        self.assertEqual(sdk.method_calls, [call.close_device(), call.close_device()])

    def test_robot_propagates_sdk_close_failure_and_releases_exited_owner(self):
        cfg = HandConfig(comm_type="ethercat", device_name="fake0", device_id=42)
        robot = Robot(ArmConfig(), cfg, motion=MotionAuthority())
        hand = robot.hand = XHandProcess(cfg)
        with fake_owner() as bus:
            try:
                hand.connect()
                bus.mode.value = b"close_error"
                with self.assertRaisesRegex(OSError, "close failed"):
                    robot.close()
                self.assertTrue(hand.is_closed)
                self.assertIsNone(robot.hand)
                self.assertEqual(bus.closes.value, 1)
            finally:
                hand.disconnect()
