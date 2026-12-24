"""XHand SDK 连接、状态查询、位置写入与告警。"""

import logging
import os
import stat
import time
from collections.abc import Sequence
from math import ceil
from typing import Any

import numpy as np

from dexmani_real.configs.devices.xhand import MAX_COMMAND_HZ, XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF, XHAND_RATED_LIMITS, validate_hand_target
from dexmani_real.robots import commands
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HandChannels, SDKWrite
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration

logger = logging.getLogger(__name__)

SDK_PROTOCOL = {"ethercat": "EtherCAT", "serial": "RS485"}
CONNECT_TIMEOUT_S = 2.0
CONNECT_POLL_INTERVAL_S = 0.02
# 本机原生 SDK 1.4.2 的串口状态和位置请求等满 100 ms 后，丢包也可能返回 0。
# 读可能拿到全零或缓存帧，写不能据此确认。此期限独立于上层的反馈时效和动作截止时间。
SERIAL_REPLY_TIMEOUT_NS = 100_000_000
TACTILE_SENSOR_IDS = (0x11, 0x12, 0x13, 0x14, 0x15)
POSITION_MODE = 3
# XHAND 1 手册 5.2，所有位置写入按 SDK 调用起点限频。
MIN_SEND_PERIOD_NS = ceil(1e9 / MAX_COMMAND_HZ)


class XHandError(commands.RobotError):
    def __init__(self, operation: str, code: int, message: str):
        super().__init__(operation, int(code), str(message))

    def __str__(self) -> str:
        operation, code, message = self.args
        return f"XHand {operation} failed: code={code} msg={message}"


class XHand:
    def __init__(self, config: XHandConfig, *, tactile_channels: tuple[str, ...], io: HandChannels):
        self.cfg = config
        self.tactile_channels = tactile_channels
        self.io = io
        self.request_id = 0
        self.operation = "send"
        self.last_write_ns = 0
        self.hold_tor_max: Sequence[int] = config.tor_max
        self.consecutive_read_crc = 0
        self.next_warning_ns: dict[str, int] = {}
        self.control: Any = None
        self.command: Any = None
        self.calibration = TactileCalibration()

    def connect(self, *, cancel_requested) -> feedback.XHandState:
        """设备发现与首帧读取共用期限；命令与上层缓存使用同一份实测状态。"""
        if self.control is not None:
            raise RuntimeError("XHand still owns a device handle; disconnect the old connection before reconnecting")
        from xhand_controller import xhand_control

        # run_hand 独占句柄，部分连接失败也在它的 finally 中断开一次。
        if cancel_requested():
            raise commands.OperationCancelled("XHand connection cancelled")
        self.control = xhand_control.XHandControl()
        device_name = self.open_device()
        deadline_ns = time.monotonic_ns() + int(CONNECT_TIMEOUT_S * 1e9)
        hand_ids: list[int] = []
        while time.monotonic_ns() < deadline_ns:
            if cancel_requested():
                raise commands.OperationCancelled("XHand connection cancelled")
            # SDK 的串口读取线程异步发现设备；这里只查询已发现的 ID。
            hand_ids = self.control.list_hands_id()
            sample = self.get_state(deadline_ns=deadline_ns) if self.cfg.device_id in hand_ids else None
            if cancel_requested():
                raise commands.OperationCancelled("XHand connection cancelled")
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                break
            if sample is not None:
                self.command = self._make_command(xhand_control, sample.qpos)
                logger.info(
                    "XHand device_id=%d connected on %s, discovered=%s", self.cfg.device_id, device_name, hand_ids
                )
                return sample
            time.sleep(min(CONNECT_POLL_INTERVAL_S, remaining_ns / 1e9))
        detail = f"no feedback for device_id={self.cfg.device_id} on {device_name}, discovered={hand_ids}"
        raise XHandError("connect", -1, detail)

    def open_device(self) -> str:
        device_name = self.cfg.device_name
        if device_name is None:
            devices = self.control.enumerate_devices(SDK_PROTOCOL[self.cfg.comm_type])
            kind = "serial ports" if self.cfg.comm_type == "serial" else "EtherCAT interfaces"
            if not devices:
                raise XHandError("connect", -2, f"no {kind} found")
            if len(devices) > 1:
                raise XHandError("connect", -2, f"multiple {kind} found: {devices}; set hand.device_name")
            (device_name,) = devices

        if self.cfg.comm_type == "serial":
            if not stat.S_ISCHR(os.stat(device_name).st_mode):
                raise ValueError(f"serial port {device_name} is not a character device")
            if not os.access(device_name, os.R_OK | os.W_OK):
                raise PermissionError(f"serial port {device_name} is not readable and writable by the current user")
            error = self.control.open_serial(device_name, self.cfg.baudrate)
        else:
            error = self.control.open_ethercat(device_name)
        if error.error_code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent("connect", error.error_message)
        elif error.error_code != 0:
            raise XHandError("connect", error.error_code, f"{device_name}: {error.error_message}")
        return device_name

    def disconnect(self) -> None:
        self.command = None
        if self.control is not None:
            self.control.close_device()
            self.control = None

    def reset_tactile_sensors(self, cancel_requested) -> dict[int, int]:
        """一次五指请求；返回码不证明物理零点效果，操作者可显式重试。"""
        results: dict[int, int] = {}
        for sensor_id in TACTILE_SENSOR_IDS:
            if cancel_requested():
                raise commands.OperationCancelled(
                    f"触觉复位请求已中断，已完成 {len(results)}/5 次 SDK 调用；已发送的请求不会撤销。"
                )
            if not results:
                self.calibration.begin_reset(results)
            reply = self.control.reset_sensor(self.cfg.device_id, sensor_id)
            code = results[sensor_id] = int(reply.error_code)
            operation = f"tactile reset sensor=0x{sensor_id:02x}"
            if code == feedback.OVERCURRENT_WARNING_CODE:
                self._report_overcurrent(operation, reply.error_message)
                break
            if code == feedback.COMMUNICATION_CRC_ERROR_CODE or code in feedback.TACTILE_ERRORS:
                logger.warning("XHand %s unconfirmed: code=%d %s", operation, code, reply.error_message)
            elif code != 0:
                raise XHandError(operation, code, reply.error_message)
        logger.info("五指触觉复位请求结果：%s；未确认物理零点效果。", results)
        return results

    def _serial_reply_timed_out(self, started_ns: int, reply_ns: int) -> bool:
        return self.cfg.comm_type == "serial" and reply_ns - started_ns >= SERIAL_REPLY_TIMEOUT_NS

    def _discard_crc(self, started_ns: int) -> None:
        self.io.last_invalid_read_ns.value = started_ns
        self.consecutive_read_crc += 1
        if self.consecutive_read_crc >= 2 or self.io.strict_crc or self.io.stop.is_set():
            self.io.stream_gap_ns.value = started_ns
        self.warn_limited("read_crc", "XHand read CRC; payload discarded")

    def get_state(
        self, *, deadline_ns: int | None = None, tactile_channels: tuple[str, ...] | None = None
    ) -> feedback.XHandState | None:
        """只查询一次，坏帧不更新缓存。SDK 没有采样时间，保留查询起点。"""
        if self.control is None:
            raise commands.RobotError("XHand is not connected")
        if tactile_channels is None:
            tactile_channels = self.tactile_channels
        query_started_ns = time.monotonic_ns()
        expires = query_started_ns + self.cfg.feedback_max_age_ns
        if deadline_ns is not None:
            expires = min(expires, deadline_ns)
        if query_started_ns >= expires:
            return None
        error, raw_state = self.control.read_state(self.cfg.device_id, True)
        reply_ns = time.monotonic_ns()
        decoded = self._decode_joint_reply(
            raw_state, error, query_started_ns=query_started_ns, reply_ns=reply_ns, expires_ns=expires
        )
        if decoded is None:
            return None
        state, joints = decoded
        if not tactile_channels:
            return state

        code = int(error.error_code)
        bias = self.calibration.active_bias
        for name, sample in feedback.tactile_samples(raw_state, joints, code, tactile_channels, bias):
            state.tactile[name] = sample
            if not sample.valid.all():
                fingers = np.flatnonzero(~sample.valid).tolist()
                self.warn_limited(name, "XHand tactile %s unavailable on fingers %s (code=%s)", name, fingers, code)
        return state

    def _decode_joint_reply(
        self, raw_state, error, *, query_started_ns: int, reply_ns: int, expires_ns: int
    ) -> tuple[feedback.XHandState, dict[int, Any]] | None:
        """先检查通信、板卡和过流。即使位置过期，也不能丢掉本次告警。"""
        code = int(error.error_code)
        timed_out = self._serial_reply_timed_out(query_started_ns, reply_ns)
        if timed_out:
            self.io.last_invalid_read_ns.value = self.io.stream_gap_ns.value = query_started_ns
            self.consecutive_read_crc = 0
            self.warn_limited("read_timeout", "XHand serial read timed out (code=%d); payload discarded", code)
        if code == feedback.COMMUNICATION_CRC_ERROR_CODE:
            if not timed_out:
                self._discard_crc(query_started_ns)
            return None
        if code not in (0, feedback.OVERCURRENT_WARNING_CODE) and code not in feedback.TACTILE_ERRORS:
            raise XHandError("read", code, error.error_message)
        warned = code == feedback.OVERCURRENT_WARNING_CODE
        # 串口超时的零填充包没有可解析的位置。独立板卡故障和 SDK 告警仍须处理。
        if raw_state is None and not (warned or timed_out):
            raise XHandError("read", code, "missing state payload")
        try:
            parsed = feedback.parse_joints(raw_state, timed_out=timed_out) if raw_state is not None else None
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            if warned:
                self._report_overcurrent("read", error.error_message, reply_ns=reply_ns)
            raise XHandError("read", code, f"invalid joint payload: {exc}") from exc
        if parsed is None:
            if warned:
                self._report_overcurrent("read", error.error_message, reply_ns=reply_ns)
            if raw_state is not None and not timed_out:
                self._discard_crc(query_started_ns)
            return None

        qpos, joints, overcurrent_joint_mask = parsed
        warned = warned or bool(overcurrent_joint_mask.any())
        valid = not timed_out and time.monotonic_ns() < expires_ns
        if warned:
            self._report_overcurrent(
                "read", error.error_message, code, overcurrent_joint_mask if valid else None, reply_ns=reply_ns
            )
        if not valid:
            return None
        self.consecutive_read_crc = 0

        return feedback.XHandState(qpos, query_started_ns, warned, overcurrent_joint_mask), joints

    def send_position(
        self, target: np.ndarray, *, tor_max: Sequence[int], feedback_timestamp_ns: int, deadline_ns: int, check_abort
    ) -> int:
        """同一位置目标只在原截止时间内重试 CRC，成功及过流回执均须按期到达。"""
        if self.command is None:
            raise RuntimeError("XHand command path is not initialized")
        # 普通目标已校验操作限位，实测位置保持使用额定限位。
        target = validate_hand_target(target, *XHAND_RATED_LIMITS)
        for joint, value, limit in zip(self.command.finger_command, target, tor_max, strict=True):
            joint.tor_max = int(limit)
            joint.mode = POSITION_MODE
            joint.position = float(value)

        deadline_ns = min(deadline_ns, feedback_timestamp_ns + self.cfg.feedback_max_age_ns)
        reserve = self.cfg.submission_budget_ns
        for write in self.io.writes:
            earliest = self.io.next_send_ns.value
            now = time.monotonic_ns()
            if max(now, earliest) + reserve >= deadline_ns:
                break
            if now < earliest:
                check_abort()
                time.sleep((earliest - now) / 1e9)

            # 先向父进程标记可能写入，再复查撤销和预算，进入 SDK 时记实际起点。
            write.reply_ns = 0
            write.started_ns = time.monotonic_ns()
            try:
                check_abort()
            except BaseException:
                write.started_ns = 0
                raise
            if time.monotonic_ns() + reserve >= deadline_ns:
                write.started_ns = 0
                break
            self.hold_tor_max = tor_max
            code = self._send_command(write)
            # SDK 回执与父进程确认分别计时，避免进程切换改写已发生的写入。
            if write.reply_ns >= deadline_ns:
                raise commands.HandCommandUnconfirmed(
                    f"XHand submission confirmation missed deadline (code={code}, "
                    f"reply_ns={write.reply_ns}, deadline_ns={deadline_ns})"
                )
            if code != feedback.COMMUNICATION_CRC_ERROR_CODE:
                return code
            reserve = max(reserve, write.reply_ns - write.started_ns, MIN_SEND_PERIOD_NS)
        if self.io.writes[0].started_ns:
            raise commands.HandCommandUnconfirmed("XHand command delivery unconfirmed after write CRC replies")
        raise commands.CommandExpired("XHand command expired before SDK submission")

    def _send_command(self, write: SDKWrite) -> int:
        write.started_ns = time.monotonic_ns()
        self.io.next_send_ns.value = write.started_ns + MIN_SEND_PERIOD_NS
        try:
            error = self.control.send_command(self.cfg.device_id, self.command)
        finally:
            # 即使写入结果未知，保持也要使用 SDK 调用结束后的实测。
            self.last_write_ns = time.monotonic_ns()
        code = int(error.error_code)
        write.return_code = code
        write.reply_ns = self.last_write_ns
        if code not in (0, feedback.OVERCURRENT_WARNING_CODE, feedback.COMMUNICATION_CRC_ERROR_CODE):
            raise XHandError("send", code, error.error_message)
        if code == feedback.COMMUNICATION_CRC_ERROR_CODE:
            self.warn_limited("write_crc", "XHand write CRC; target delivery unconfirmed")
            return code
        if code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent("send", error.error_message, reply_ns=write.reply_ns)
        if self._serial_reply_timed_out(write.started_ns, write.reply_ns):
            raise commands.HandCommandUnconfirmed(
                f"XHand serial write timed out (code={code}); target delivery unconfirmed"
            )
        return code

    def warn_limited(self, key: str, message: str, *args) -> None:
        now_ns = time.monotonic_ns()
        if now_ns >= self.next_warning_ns.get(key, 0):
            logger.warning(message, *args)
            self.next_warning_ns[key] = now_ns + 1_000_000_000

    def _report_overcurrent(
        self,
        operation: str,
        message: str,
        code: int = feedback.OVERCURRENT_WARNING_CODE,
        mask: np.ndarray | None = None,
        *,
        reply_ns: int | None = None,
    ) -> None:
        now = time.monotonic_ns()
        warn_only = self.io.safety.warn_only.value
        if not warn_only:
            self.io.safety.overcurrent_ns.value = now
            self.io.stop.set()
        # 按 SDK 回包时间归属告警。解析与发布的延迟由 available_ns 单独反映。
        self.io.warnings.write(
            timestamp_ns=now if reply_ns is None else reply_ns,
            operation=self.operation if operation == "send" else operation,
            request_id=self.request_id,
            sdk_code=code,
            joint_mask=False if mask is None else mask,
        )
        # 持续告警限频。写入先告警、读取后补关节编号时，两条信息均保留。
        joints = np.flatnonzero(mask).tolist() if mask is not None else []
        self.warn_limited(
            f"overcurrent:{operation}:{code}:{joints}:{warn_only}",
            "XHand 过流告警 %s sdk_code=%d joints=%s%s %s。%s，请检查物体支撑、堵转与设备保护状态。",
            operation,
            code,
            joints or "unknown",
            f" joint_code={feedback.OVERCURRENT_BOARD_CODE}" if joints else "",
            message.strip() if code else "关节板报告过流",
            "仅提示，未请求停止" if warn_only else "已请求停止",
        )

    def _make_command(self, sdk: Any, qpos: np.ndarray) -> Any:
        """用首帧已校验的关节位置初始化命令。"""
        command = sdk.HandCommand_t()
        joints = command.finger_command
        if len(joints) != HAND_DOF:
            raise ValueError(f"XHand SDK command must provide {HAND_DOF} joint slots, got {len(joints)}")
        for index, joint in enumerate(joints):
            joint.id = index
            joint.position = float(qpos[index])
            joint.kp = self.cfg.kp[index]
            joint.ki = self.cfg.ki
            joint.kd = self.cfg.kd
            joint.tor_max = self.cfg.tor_max[index]
            joint.mode = POSITION_MODE
            joint.res0 = joint.res1 = joint.res2 = joint.res3 = 0
        return command
