import unittest
from unittest.mock import Mock, patch

from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.xhand.driver import POST_EC_DISCONNECT_S, XHand


class XHandDisconnectTests(unittest.TestCase):
    def test_ethercat_close_uses_no_joint_firmware_command(self):
        hand = XHand(HandConfig(comm_type="ethercat", device_name=None))
        hand.is_connected = True
        hand.control = sdk = Mock(spec_set=["close_device"])
        with patch("dexmani_real.robot.xhand.driver.time.sleep") as sleep:
            hand.disconnect()
        sdk.close_device.assert_called_once_with()
        sleep.assert_called_once_with(POST_EC_DISCONNECT_S)
        self.assertFalse(hand.is_connected)
        self.assertIsNone(hand.control)
