"""Spawn the production owner with a fake native SDK installed only in the child."""

import multiprocessing as mp
import os
import signal
import sys
import time
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import patch

from dexmani_real.robot.xhand.driver import COMMUNICATION_CRC_ERROR_CODE
from dexmani_real.robot.xhand.process import _run_hand


class Bus:
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.mode = ctx.RawArray("c", 32)
        self.pid = ctx.RawValue("i", 0)
        self.reads = ctx.RawValue("i", 0)
        self.writes = ctx.RawValue("i", 0)
        self.closes = ctx.RawValue("i", 0)
        self.resets = ctx.RawValue("i", 0)
        self.blocked = ctx.RawValue("b", False)
        self.target = ctx.RawArray("d", 12)
        self.limits = ctx.RawArray("i", 12)


def reply(code=0):
    return NS(error_code=code, error_message=f"fake SDK code {code}")


def _fake_owner(bus, cfg, channels, defer_crc, io, pipe, timing):
    # Even a regression in parent teardown cannot leave this injected hang alive forever.
    signal.alarm(10)

    class Control:
        def __init__(self):
            bus.pid.value = os.getpid()

        def open_ethercat(self, name):
            assert name == "fake0"
            return reply()

        def list_hands_id(self):
            return [7, 42]

        def read_state(self, hand_id, fresh):
            assert hand_id == 42 and fresh is True
            bus.reads.value += 1
            mode = bus.mode.value
            if mode in (b"read_block", b"ignore_term"):
                if mode == b"ignore_term":
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                bus.blocked.value = True
                while bus.mode.value == mode:
                    time.sleep(0.005)
            if mode == b"exit":
                os._exit(37)
            if mode == b"read_error":
                return reply(4242), None
            if mode == b"read_crc_once":
                bus.mode.value = b""
                return reply(COMMUNICATION_CRC_ERROR_CODE), None
            if mode == b"read_crc":
                return reply(COMMUNICATION_CRC_ERROR_CODE), None
            joints = [NS(id=i, position=p, commboard_err=0,
                         jonitboard_err=110 if mode == b"partial" and i == 7 else 0,
                         tipboard_err=201 if mode == b"partial" and i == 5 else 0)
                      for i, p in enumerate(cfg.home_qpos_rad)]
            point = NS(fx=1, fy=2, fz=3)
            sensor = NS(calc_force=point, raw_force=[point] * 120)
            sensors = [sensor] * (4 if mode == b"partial" else 5)
            return reply(), NS(finger_state=joints, sensor_data=sensors)

        def send_command(self, hand_id, command):
            assert hand_id == 42
            bus.writes.value += 1
            bus.target[:] = [j.position for j in command.finger_command]
            bus.limits[:] = [j.tor_max for j in command.finger_command]
            mode = bus.mode.value
            if mode in (b"write_block", b"late"):
                bus.blocked.value = True
                while bus.mode.value == mode:
                    time.sleep(0.005)
            if mode == b"write_crc":
                bus.mode.value = b""
                return reply(COMMUNICATION_CRC_ERROR_CODE)
            if mode == b"write_exit":
                os._exit(38)
            if mode == b"write_error":
                return reply(4243)
            return reply()

        def reset_sensor(self, hand_id, sensor_id):
            assert hand_id == 42 and 0x11 <= sensor_id <= 0x15
            bus.resets.value += 1
            while bus.mode.value == b"slow_reset" and not io.cancel.value:
                time.sleep(0.002)
            return reply()

        def close_device(self):
            bus.closes.value += 1
            if bus.mode.value == b"close_error":
                raise OSError("close failed")

        def get_sdk_version(self):
            return "1.5.2"

        def read_version(self, hand_id, board):
            return reply(), "1.0"

        def read_device_info(self, hand_id):
            return reply(), NS(serial_number="demo", hand_id=42, ev_hand=1)

        def get_hand_type(self, hand_id):
            return reply(), "right"

    sdk = NS(XHandControl=Control, HandCommand_t=lambda: NS(finger_command=[NS() for _ in range(12)]))
    sys.modules["xhand_controller"] = NS(xhand_control=sdk)
    if bus.mode.value == b"wrong_id":
        # Corrupt only a motion acknowledgement, after a real SDK call.
        send = pipe.send

        def send_wrong_id(message):
            request, result, error, metadata = message
            send((99 if request == 2 else request, result, error, metadata))
        pipe.send = send_wrong_id
    _run_hand(cfg, channels, defer_crc, io, pipe, timing)


@contextmanager
def fake_owner():
    bus = Bus()
    with patch("dexmani_real.robot.xhand.process._run_hand", partial(_fake_owner, bus)):
        yield bus
