import time
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import Any
import numpy as np
from dexmani_real.configs.real import MAX_COMMAND_HZ, XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF, XHAND_RATED_LIMITS, validate_hand_target
from dexmani_real.robots import commands
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HandChannels
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration
from dexmani_real.utils import logger, reject_if, require

SDK_PROTOCOL = {"ethercat": "EtherCAT", "serial": "RS485"}
CONNECT_TIMEOUT_S, CONNECT_POLL_INTERVAL_S = 2.0, 0.02
# 本机原生 SDK 1.4.2 的串口状态和位置请求等满 100 ms 后，丢包也可能返回 0。
# 读可能拿到全零或缓存帧，写不能据此确认。此期限独立于上层的反馈时效和动作截止时间。
SERIAL_REPLY_TIMEOUT_NS = 100_000_000
TACTILE_SENSOR_IDS = (0x11, 0x12, 0x13, 0x14, 0x15)
POSITION_MODE = 3
MIN_SEND_PERIOD_NS = ceil(1e9 / MAX_COMMAND_HZ)  # XHAND 1 手册 5.2，所有位置写入按 SDK 调用起点限频。

class XHandError(commands.RobotError):
    def __str__(self) -> str:
        operation, code, message = self.args
        return f"XHand {operation} failed: code={code} msg={message}"

class XHand:
    def __init__(self, config: XHandConfig, *, tactile_channels: tuple[str, ...], io: HandChannels):
        self.cfg, self.tactile_channels, self.io = config, tactile_channels, io
        self.request_id, self.operation = 0, "send"
        self.last_write_ns = 0
        self.hold_tor_max: Sequence[int] = config.tor_max
        self.next_warning_ns: dict[tuple[str, bool], int] = {}
        self.control: Any = None
        self.command: Any = None
        self.calibration = TactileCalibration()

    def connect(self, *, cancel_requested) -> feedback.XHandState:
        reject_if(self.control is not None, "XHand already open", RuntimeError)
        from xhand_controller import xhand_control
        reject_if(cancel_requested(), "XHand connection cancelled", commands.OperationCancelled)
        cfg = self.cfg
        self.control = sdk = xhand_control.XHandControl()
        name = cfg.device_name
        if name is None:
            devices = sdk.enumerate_devices(SDK_PROTOCOL[cfg.comm_type])
            if len(devices) != 1:
                raise XHandError("connect", -2, f"set hand.device_name, found {devices}")
            name = devices[0]
        if cfg.comm_type == "serial":
            require(Path(name).is_char_device(), f"invalid serial port {name}")
            error = sdk.open_serial(name, cfg.baudrate)
        else:
            error = sdk.open_ethercat(name)
        if error.error_code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent("connect", error.error_message)
        elif error.error_code:
            raise XHandError("connect", error.error_code, error.error_message)
        deadline = time.monotonic_ns() + int(CONNECT_TIMEOUT_S * 1e9)  # 串口设备异步发现。首次有效实测之前不创建位置命令。
        while time.monotonic_ns() < deadline:
            reject_if(cancel_requested(), "XHand connection cancelled", commands.OperationCancelled)
            if cfg.device_id in sdk.list_hands_id():
                state = self.get_state(deadline_ns=deadline)
                self.command = self._make_command(xhand_control, state.qpos)
                logger.info("XHand %s on %s", cfg.device_id, name)
                return state
            time.sleep(CONNECT_POLL_INTERVAL_S)
        raise XHandError("connect", -1, f"no feedback for device {cfg.device_id} on {name}")

    def disconnect(self):
        if self.control is not None:
            self.control.close_device()
            self.control = self.command = None

    def reset_tactile_sensors(self, cancel_requested) -> dict[int, int]:
        """一次五指请求；返回码不证明物理零点效果，操作者可显式重试。"""
        results: dict[int, int] = {}
        for sensor_id in TACTILE_SENSOR_IDS:
            reject_if(cancel_requested(), f"复位取消，已调用 SDK {len(results)}/5 次", commands.OperationCancelled)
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

    def get_state(self, *, deadline_ns=None, tactile_channels=None) -> feedback.XHandState:
        """用 SDK 查询起点标记关节反馈。过期回包中的过流告警仍要记录。"""
        start = time.monotonic_ns()
        if deadline_ns is not None and start >= deadline_ns:
            raise commands.FeedbackUnavailable("XHand feedback deadline expired")
        error, raw = self.control.read_state(self.cfg.device_id, True)
        reply, code = time.monotonic_ns(), int(error.error_code)
        timeout = self._serial_reply_timed_out(start, reply)
        warned = code == feedback.OVERCURRENT_WARNING_CODE
        if not warned and code not in (0, feedback.COMMUNICATION_CRC_ERROR_CODE, *feedback.TACTILE_ERRORS):
            raise XHandError("read", code, error.error_message)
        parsed = None
        try:
            if raw is not None and code != feedback.COMMUNICATION_CRC_ERROR_CODE:
                parsed = feedback.parse_joints(raw, timed_out=timeout)
        finally:
            if warned and parsed is None:  # 即使帧不可用也要处理回包携带的过流告警。
                self._report_overcurrent("read", error.error_message, reply_ns=reply)
        if parsed is None:
            raise XHandError("invalid feedback", code, f"serial_timeout={timeout}")
        qpos, joints, mask = parsed
        warned = warned or bool(mask.any())
        expires = start + self.cfg.feedback_max_age_ns
        if deadline_ns is not None:
            expires = min(expires, deadline_ns)
        valid = not timeout and time.monotonic_ns() < expires
        if warned:
            self._report_overcurrent("read", error.error_message, code, mask if valid else None, reply_ns=reply)
        if timeout:
            raise XHandError("read", code, "serial timeout")
        reject_if(not valid, "XHand feedback expired during read", commands.FeedbackUnavailable)
        channels = self.tactile_channels if tactile_channels is None else tactile_channels
        bias = self.calibration.bias if self.calibration.bias_applied else None
        tactile = dict(feedback.tactile_samples(raw, joints, code, channels, bias)) if channels else {}
        return feedback.XHandState(qpos, start, warned, mask, tactile)

    def send_position(self, target, feedback_timestamp_ns, deadline_ns, check_abort, *, tor_max: Sequence[int] | None = None):
        """位置目标只写一次，成功及过流回执均须按期到达。"""
        reject_if(self.command is None, "XHand uninitialized", RuntimeError)
        target = validate_hand_target(target, *XHAND_RATED_LIMITS)  # 普通目标已校验操作限位，实测位置保持使用额定限位。
        if tor_max is None:
            tor_max = self.cfg.tor_max
        for joint, value, limit in zip(self.command.finger_command, target, tor_max, strict=True):
            joint.position, joint.tor_max, joint.mode = float(value), int(limit), POSITION_MODE
        deadline_ns = min(deadline_ns, feedback_timestamp_ns + self.cfg.feedback_max_age_ns)
        latest, earliest = deadline_ns - self.cfg.submission_budget_ns, self.io.next_send_ns.value
        reject_if(earliest >= latest, "XHand insufficient time for submission", commands.CommandExpired)
        if (delay := earliest - time.monotonic_ns()) > 0:
            check_abort()
            time.sleep(delay / 1e9)
        check_abort()
        write = self.io.write
        if (started := time.monotonic_ns()) >= latest:
            raise commands.CommandExpired("XHand command expired before SDK submission")
        write.started_ns = started
        self.hold_tor_max = tor_max
        self.io.next_send_ns.value = write.started_ns + MIN_SEND_PERIOD_NS
        try:
            error = self.control.send_command(self.cfg.device_id, self.command)
        finally:
            self.last_write_ns = time.monotonic_ns()  # 即使写入结果未知，保持也要使用 SDK 调用结束后的实测。
        code = int(error.error_code)
        write.return_code, write.reply_ns = code, self.last_write_ns
        if code not in (0, feedback.OVERCURRENT_WARNING_CODE, feedback.COMMUNICATION_CRC_ERROR_CODE):
            raise XHandError("send", code, error.error_message)
        reject_if(code == feedback.COMMUNICATION_CRC_ERROR_CODE, "XHand write CRC", commands.HandCommandUnconfirmed)
        if code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent(self.operation, error.error_message, reply_ns=write.reply_ns)
        if write.reply_ns >= deadline_ns or self._serial_reply_timed_out(write.started_ns, write.reply_ns):
            raise commands.HandCommandUnconfirmed(f"late XHand reply (code={code})")
        return code

    def _report_overcurrent(self, operation, message, code=feedback.OVERCURRENT_WARNING_CODE, mask=None, *, reply_ns=None):
        now = time.monotonic_ns()
        warn_only = self.io.safety.warn_only.value
        if not warn_only:
            self.io.safety.overcurrent.value = True
            self.io.stop.set()
        stamp = now if reply_ns is None else reply_ns  # 按 SDK 回包时间归属告警。解析与发布的延迟由 available_ns 单独反映。
        entry = {"operation": operation, "request_id": self.request_id, "sdk_code": code}
        self.io.warnings.write(**entry, timestamp_ns=stamp, joint_mask=False if mask is None else mask)
        key = operation, bool(warn_only)  # 告警逐条录制，每类操作的控制台消息每秒最多一次。
        if now >= self.next_warning_ns.get(key, 0):
            self.next_warning_ns[key] = now + 1_000_000_000
            joints = np.flatnonzero(mask).tolist() if mask is not None else []
            action = "仅提示" if warn_only else "已请求停止"
            logger.warning("XHand %s 过流告警 %s joints=%s %s，%s", operation, code, joints, message, action)

    def _make_command(self, sdk: Any, qpos: np.ndarray) -> Any:
        command = sdk.HandCommand_t()  # 沿用 LeFranX 的命令复用方式。每次写入仍显式指定位置模式和本次的力矩上限。
        joints, cfg = command.finger_command, self.cfg
        require(len(joints) == HAND_DOF, "wrong XHand joint count")
        for i, joint in enumerate(joints):
            joint.id, joint.mode, joint.position = i, POSITION_MODE, float(qpos[i])
            joint.kp, joint.ki, joint.kd, joint.tor_max = cfg.kp[i], cfg.ki, cfg.kd, cfg.tor_max[i]
            joint.res0 = joint.res1 = joint.res2 = joint.res3 = 0
        return command
