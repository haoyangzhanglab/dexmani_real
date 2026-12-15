"""XHand SDK 读写、命令回执及触觉处理。"""

import ctypes
import logging
import os
import stat
import time
from typing import Any

import numpy as np

from dexmani_real.config.xhand import HandConfig
from dexmani_real.geometry.robot_model import HAND_DOF, XHAND_RATED_LIMITS, validate_hand_target
from dexmani_real.robot.commands import (
    CommandExpired,
    FeedbackUnavailable,
    HandCommandUnconfirmed,
    OperationCancelled,
    RobotError,
)
from dexmani_real.robot.xhand import feedback
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger(__name__)

SDK_PROTOCOL = {"ethercat": "EtherCAT", "serial": "RS485"}
CONNECT_TIMEOUT_S = 2.0
CONNECT_POLL_INTERVAL_S = 0.02
COMMUNICATION_CRC_ERROR_CODE = 1_501_070
TACTILE_SENSOR_IDS = (0x11, 0x12, 0x13, 0x14, 0x15)
TACTILE_CALIBRATION_INTERVAL_NS = 20_000_000
POSITION_MODE = 3


def _within_tactile_limits(channels, limits):
    return all(np.max(np.linalg.norm(values, axis=-1)) <= limit for values, limit in zip(channels, limits, strict=True))


class XHandError(RobotError):
    def __init__(self, operation: str, code: int, message: str):
        super().__init__(operation, int(code), str(message))

    def __str__(self) -> str:
        operation, code, message = self.args
        return f"XHand {operation} failed: code={code} msg={message}"


class SDKWrite(ctypes.Structure):
    """单次 SDK 写。reply_ns 最后发布，0 表示尚无回执。"""

    _fields_ = [("started_ns", ctypes.c_int64), ("return_code", ctypes.c_int64), ("reply_ns", ctypes.c_int64)]


class XHandCRC(ctypes.Structure):
    """Single-writer counters, readable while the next SDK call is blocked."""

    _counts = ("read_errors", "write_errors", "read_recoveries", "write_recoveries")
    _fields_ = [(name, ctypes.c_int64) for name in (*_counts, "consecutive_read_crc", "last_read_crc_ns")]

    def counts(self):
        return {name: getattr(self, name) for name in self._counts}


class XHand:
    def __init__(self, config: HandConfig, *, tactile_channels: tuple[str, ...], crc: XHandCRC, write_slots):
        self.cfg = config
        self.tactile_channels = tactile_channels
        self.crc = crc
        self._write_crc_pending = False
        self.next_warning_ns: dict[str, int] = {}
        self._overcurrent_warned = False
        self.control: Any = None
        self.command: Any = None
        self.write_slots = write_slots
        self.tactile_reset_metadata: dict[str, object] = {}
        self._tactile_bias: tuple[np.ndarray, np.ndarray] | None = None
        self._tactile_bias_time_ns: int | None = None
        self._tactile_bias_applied = False
        self._tactile_calibration_issue: str | None = "not calibrated"

    def connect(self, *, cancel_requested) -> feedback.XHandState:
        """设备发现与首帧读取共用期限；命令与上层缓存使用同一份实测状态。"""
        if self.control is not None:
            raise RuntimeError("XHand still owns a device handle; disconnect the old connection before reconnecting")
        from xhand_controller import xhand_control

        # run_hand 独占句柄，部分连接失败也在它的 finally 中断开一次。
        if cancel_requested():
            raise OperationCancelled("XHand connection cancelled")
        self.control = xhand_control.XHandControl()
        device_name = self.open_device()
        deadline_ns = time.monotonic_ns() + int(CONNECT_TIMEOUT_S * 1e9)
        hand_ids: list[int] = []
        while time.monotonic_ns() < deadline_ns:
            if cancel_requested():
                raise OperationCancelled("XHand connection cancelled")
            # SDK 的串口读取线程异步发现设备；这里只查询已发现的 ID。
            hand_ids = self.control.list_hands_id()
            sample = self.get_state(deadline_ns=deadline_ns) if self.cfg.device_id in hand_ids else None
            if cancel_requested():
                raise OperationCancelled("XHand connection cancelled")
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
            self.warn_overcurrent("connect", error.error_message)
        elif error.error_code != 0:
            raise XHandError("connect", error.error_code, f"{device_name}: {error.error_message}")
        return device_name

    def device_info(self):
        """Read SDK diagnostic fields; only plain values cross the process boundary."""
        device_id = self.cfg.device_id
        software = self.control.get_sdk_version()
        err, version = self.control.read_version(device_id, 0)
        version_result = err.error_code, version if not err.error_code else None
        err, info = self.control.read_device_info(device_id)
        if err.error_code or info is None:
            return software, version_result, (err.error_code, None), None
        fields = "".join(info.serial_number[:16]), info.hand_id, info.ev_hand
        err, hand_type = self.control.get_hand_type(device_id)
        return software, version_result, (0, fields), (err.error_code, hand_type if not err.error_code else None)

    def disconnect(self) -> None:
        self.command = None
        if self.control is not None:
            self.control.close_device()
            self.control = None

    def _reset_tactile_sensors(self, cancel_requested) -> dict[int, int]:
        """一次五指请求；返回码不证明物理零点效果，操作者可显式重试。"""
        results: dict[int, int] = {}
        for sensor_id in TACTILE_SENSOR_IDS:
            if cancel_requested():
                raise OperationCancelled(
                    f"触觉复位请求已中断，已完成 {len(results)}/5 次 SDK 调用；已发送的请求不会撤销。"
                )
            if not results:
                # 复位可能改变硬件零点，即使回执未确认也保留旧 Bias 仅供追溯。
                self._tactile_bias_applied = False
                self._tactile_calibration_issue = "SDK reset without verified calibration"
                self.tactile_reset_metadata = {
                    "hand_tactile_reset_time_ns": time.time_ns(),
                    "hand_tactile_reset_result": results,
                }
            reply = self.control.reset_sensor(self.cfg.device_id, sensor_id)
            code = results[sensor_id] = int(reply.error_code)
            operation = f"tactile reset sensor=0x{sensor_id:02x}"
            if code == feedback.OVERCURRENT_WARNING_CODE:
                self.warn_overcurrent(operation, reply.error_message)
            elif code == COMMUNICATION_CRC_ERROR_CODE or code in feedback.TACTILE_ERRORS:
                logger.warning("XHand %s unconfirmed: code=%d %s", operation, code, reply.error_message)
            elif code != 0:
                raise XHandError(operation, code, reply.error_message)
        logger.info("五指触觉复位请求结果：%s；未确认物理零点效果。", results)
        return results

    @property
    def tactile_calibration_metadata(self) -> dict[str, object]:
        bias = self._tactile_bias
        return {
            "calibrated": self._tactile_calibration_issue is None,
            "issue": self._tactile_calibration_issue,
            "bias_applied": self._tactile_bias_applied,
            "bias_time_ns": self._tactile_bias_time_ns,
            "bias_sdk": dict(zip(feedback.TACTILE_CHANNELS, [x.tolist() for x in bias], strict=True)) if bias else None,
        }

    def _calibration_sample(self, deadline_ns, cancel_requested):
        while time.monotonic_ns() < deadline_ns:
            if cancel_requested():
                raise OperationCancelled("XHand tactile calibration cancelled")
            state = self.get_state(deadline_ns=deadline_ns, tactile_channels=feedback.TACTILE_CHANNELS)
            if cancel_requested():
                raise OperationCancelled("XHand tactile calibration cancelled")
            now_ns = time.monotonic_ns()
            if now_ns >= deadline_ns:
                break
            if state is not None and sample_is_fresh(state.timestamp_ns, self.cfg.tactile_max_age_s, now_ns):
                tactile = state.tactile
                if all(name in tactile and tactile[name].valid.all() for name in feedback.TACTILE_CHANNELS):
                    return tuple(tactile[name].values for name in feedback.TACTILE_CHANNELS)
            time.sleep(min(TACTILE_CALIBRATION_INTERVAL_NS, deadline_ns - now_ns) / 1e9)
        return None

    def calibrate_tactile(self, *, cancel_requested) -> bool:
        """在操作者确认无接触后复位五指，原始 SDK 样本以均值校正。"""

        def fail(issue):
            self._tactile_calibration_issue = issue
            logger.warning("XHand tactile calibration unsuccessful: %s", issue)
            return False

        self._tactile_calibration_issue = "calibration incomplete"
        timeout_ns = int(self.cfg.tactile_calibration_timeout_s * 1e9)
        sample_count = self.cfg.tactile_calibration_samples + 1  # 含独立验证样本。
        min_timeout_ns = sample_count * TACTILE_CALIBRATION_INTERVAL_NS
        if timeout_ns <= min_timeout_ns:
            return fail(f"post-reset sampling requires a timeout greater than {min_timeout_ns / 1e6:g} ms")
        if self.command is None:
            raise RobotError("XHand is not connected")
        baseline = self._calibration_sample(time.monotonic_ns() + timeout_ns, cancel_requested)
        if baseline is None:
            return fail("missing fresh pre-reset tactile feedback")
        if not _within_tactile_limits(baseline, self.cfg.tactile_contact_limits):
            return fail("pre-reset contact limit exceeded")

        results = self._reset_tactile_sensors(cancel_requested)
        if any(results.values()):
            return fail("one or more sensor resets unconfirmed")

        deadline_ns = time.monotonic_ns() + timeout_ns
        samples = []
        # 拟合与残差验证分别用不同的主动查询。
        for _ in range(sample_count):
            time.sleep(TACTILE_CALIBRATION_INTERVAL_NS / 1e9)
            sample = self._calibration_sample(deadline_ns, cancel_requested)
            if sample is None:
                return fail("insufficient fresh calibration or verification samples")
            if not _within_tactile_limits(sample, self.cfg.tactile_contact_limits):
                return fail("post-reset contact limit exceeded")
            samples.append(sample)

        channels = [np.stack(values) for values in zip(*samples, strict=True)]
        bias = tuple(x[:-1].mean(axis=0, dtype=np.float64).astype(np.float32) for x in channels)
        residuals = (x - offset for x, offset in zip(channels, bias, strict=True))
        if not _within_tactile_limits(residuals, self.cfg.tactile_residual_limits):
            return fail("calibration residual limit exceeded")
        self._tactile_bias = bias
        self._tactile_bias_time_ns = time.time_ns()
        self._tactile_bias_applied = True
        self._tactile_calibration_issue = None
        logger.info("XHand tactile calibration accepted (%d fit samples)", len(samples) - 1)
        return True

    def _wait_crc_retry(self, deadline_ns: int) -> bool:
        """读写重试共用原请求期限，等待后由调用点核对实际进入 SDK 的时间。"""
        delay = self.cfg.crc_retry_interval_s
        if time.monotonic_ns() + round(delay * 1e9) >= deadline_ns:
            return False
        time.sleep(delay)
        return True

    def _query(self, deadline_ns: int, *, retry_crc: bool):
        """CRC 错误时丢弃整帧。只返回有效载荷及其本次查询时间。"""
        retries = self.cfg.crc_retries if retry_crc else 0
        for attempt in range(retries + 1):
            if attempt and not self._wait_crc_retry(deadline_ns):
                return None
            # SDK 1.5.2 无硬件采样时间，使用实际发起本次查询的时刻。
            started_ns = time.monotonic_ns()
            if started_ns >= deadline_ns:
                return None
            error, payload = self.control.read_state(self.cfg.device_id, True)
            if int(error.error_code) != COMMUNICATION_CRC_ERROR_CODE:
                return started_ns, error, payload
            self.crc.last_read_crc_ns = started_ns
            self.crc.consecutive_read_crc += 1
            self.crc.read_errors += 1
            self.warn_limited("read_crc", "XHand read CRC; payload discarded")
        return None

    def get_state(
        self, *, deadline_ns: int | None = None, retry_crc: bool = True, tactile_channels: tuple[str, ...] | None = None
    ) -> feedback.XHandState | None:
        """首帧与周期反馈共用一次查询。触觉标定始终读取两种通道。"""
        if self.control is None:
            raise RobotError("XHand is not connected")
        if tactile_channels is None:
            tactile_channels = self.tactile_channels
        retry_deadline_ns = time.monotonic_ns() + int(self.cfg.feedback_max_age_s * 1e9)
        if deadline_ns is not None:
            retry_deadline_ns = min(retry_deadline_ns, deadline_ns)
        response = self._query(retry_deadline_ns, retry_crc=retry_crc)
        if response is None:
            return None
        query_started_ns, error, raw_state = response
        code = int(error.error_code)
        if code not in (0, feedback.OVERCURRENT_WARNING_CODE) and code not in feedback.TACTILE_ERRORS:
            raise XHandError("read", code, error.error_message)
        if raw_state is None:
            raise XHandError("read", code, "missing state payload")

        try:
            qpos, joints, overcurrent_joint_mask = feedback.parse_joints(raw_state)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise XHandError("read", code, f"invalid joint payload: {exc}") from exc
        if time.monotonic_ns() >= retry_deadline_ns:
            return None
        if self.crc.consecutive_read_crc:
            self.crc.read_recoveries += 1
            self.crc.consecutive_read_crc = 0

        warned = code == feedback.OVERCURRENT_WARNING_CODE or bool(overcurrent_joint_mask.any())
        if warned:
            overcurrent_joints = np.flatnonzero(overcurrent_joint_mask).tolist()
            self.warn_overcurrent("read", f"{error.error_message}; joints={overcurrent_joints}")

        state = feedback.XHandState(qpos, query_started_ns, warned, overcurrent_joint_mask)
        if not tactile_channels:
            return state

        # 复校前检查使用当前偏置。首次复位请求前停用旧偏置，随后拟合与验证读原值。
        bias = self._tactile_bias if self._tactile_bias_applied else None
        for name, sample in feedback.tactile_samples(raw_state, joints, code, tactile_channels, bias):
            if not sample.valid.all():
                fingers = np.flatnonzero(~sample.valid).tolist()
                self.warn_limited(name, "XHand tactile %s unavailable on fingers %s (code=%s)", name, fingers, code)
            if sample.valid.any():
                state.tactile[name] = sample
        return state

    def send_position(
        self, target: np.ndarray, *, tor_max: tuple[int, ...], feedback_timestamp_ns: int, deadline_ns: int, check_abort
    ) -> int:
        """同一位置目标只在原截止时间内重试 CRC，成功及过流回执均须按期到达。"""
        if self.command is None:
            raise RuntimeError("XHand command path is not initialized")
        if feedback_timestamp_ns <= self.crc.last_read_crc_ns:
            raise FeedbackUnavailable("XHand write requires feedback newer than the last read CRC")
        # 普通目标已校验操作限位，实测位置保持使用额定限位。
        target = validate_hand_target(target, *XHAND_RATED_LIMITS)
        for joint, value, limit in zip(self.command.finger_command, target, tor_max, strict=True):
            joint.tor_max = int(limit)
            joint.mode = POSITION_MODE
            joint.position = float(value)

        for index, write in enumerate(self.write_slots):
            if index:
                check_abort()
                if not self._wait_crc_retry(deadline_ns):
                    break

            # 先发布写入边界，再检查撤销和期限。父进程撤销后未见的写入无法进入 SDK。
            write.reply_ns = 0
            write.started_ns = time.monotonic_ns()
            try:
                check_abort()
            except BaseException:
                write.started_ns = 0
                raise
            if time.monotonic_ns() >= deadline_ns:
                write.started_ns = 0
                break
            code = self._send_command(write)
            if time.monotonic_ns() >= deadline_ns:
                raise HandCommandUnconfirmed(
                    f"XHand submission confirmation missed deadline (code={code}, "
                    f"reply_ns={write.reply_ns}, deadline_ns={deadline_ns})"
                )
            if code != COMMUNICATION_CRC_ERROR_CODE:
                return code
        if self.write_slots[0].started_ns:
            raise HandCommandUnconfirmed("XHand command delivery unconfirmed after write CRC replies")
        raise CommandExpired("XHand command expired before SDK submission")

    def _send_command(self, write: SDKWrite) -> int:
        error = self.control.send_command(self.cfg.device_id, self.command)
        reply_ns = time.monotonic_ns()
        code = int(error.error_code)
        write.return_code = code
        write.reply_ns = reply_ns
        if code not in (0, feedback.OVERCURRENT_WARNING_CODE, COMMUNICATION_CRC_ERROR_CODE):
            raise XHandError("send", code, error.error_message)
        if code == COMMUNICATION_CRC_ERROR_CODE:
            self._write_crc_pending = True
            self.crc.write_errors += 1
            self.warn_limited("write_crc", "XHand write CRC; target delivery unconfirmed")
        else:
            if self._write_crc_pending:
                self.crc.write_recoveries += 1
                self._write_crc_pending = False
            if code == feedback.OVERCURRENT_WARNING_CODE:
                self.warn_overcurrent("send", error.error_message)
        return code

    def warn_limited(self, key: str, message: str, *args) -> None:
        now_ns = time.monotonic_ns()
        if now_ns >= self.next_warning_ns.get(key, 0):
            logger.warning(message, *args)
            self.next_warning_ns[key] = now_ns + 1_000_000_000

    def warn_overcurrent(self, operation: str, message: str) -> None:
        if not self._overcurrent_warned:
            logger.warning("XHand 过流告警：%s code=%d msg=%s", operation, feedback.OVERCURRENT_WARNING_CODE, message)
            self._overcurrent_warned = True

    def _make_command(self, sdk: Any, qpos: np.ndarray) -> Any:
        """用首帧已校验的关节位置初始化命令。"""
        command = sdk.HandCommand_t()
        joints = command.finger_command
        if len(joints) != HAND_DOF:
            raise ValueError(f"XHand SDK command must provide {HAND_DOF} joint slots, got {len(joints)}")
        for index, (joint, position) in enumerate(zip(joints, qpos, strict=True)):
            joint.id = index
            joint.position = float(position)
            joint.kp = self.cfg.kp[index]
            joint.ki = self.cfg.ki
            joint.kd = self.cfg.kd
            joint.tor_max = self.cfg.tor_max[index]
            joint.mode = POSITION_MODE
            joint.res0 = joint.res1 = joint.res2 = joint.res3 = 0
        return command
