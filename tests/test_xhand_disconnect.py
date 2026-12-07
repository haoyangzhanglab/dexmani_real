import unittest
from unittest.mock import Mock, call, patch

from dexmani_real.config.xarm7 import ArmConfig
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import RobotError
from dexmani_real.robot.system import Robot
from dexmani_real.robot.xhand.driver import XHand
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

    def test_robot_propagates_close_failure_and_retries_the_retained_handle(self):
        hand = XHand(HandConfig(comm_type="ethercat", device_name=None))
        motion = MotionAuthority(stop_signal=Mock(), emergency_signal=Mock())
        robot = Robot(ArmConfig(), hand.cfg, motion=motion)
        robot.hand = hand
        robot._hand_hold_tor_max = hand.cfg.tor_max
        hand.command = object()
        hand.control = sdk = Mock(spec_set=["close_device"])
        sdk.close_device.side_effect = [OSError("close failed"), None]
        with patch.object(robot, "hold_hand", return_value=True) as hold:
            with self.assertRaisesRegex(OSError, "close failed"):
                robot.close()
            self.assertIs(robot.hand, hand)
            self.assertIs(hand.control, sdk)
            self.assertFalse(hand.is_connected)
            self.assertIsNone(hand.command)
            with self.assertRaises(RobotError):
                hand.get_state()
            with self.assertRaisesRegex(RuntimeError, "still owns a device handle"):
                hand.connect()
            robot.close()
        hold.assert_called_once_with()
        self.assertEqual(sdk.method_calls, [call.close_device(), call.close_device()])
        self.assertIsNone(hand.control)
        self.assertIsNone(robot.hand)
