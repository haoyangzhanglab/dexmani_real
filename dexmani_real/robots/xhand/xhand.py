import time
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import Any
import numpy as np
from dexmani_real.configs.real import FEEDBACK_PERIOD_NS, MAX_COMMAND_HZ, XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF, XHAND_RATED_LIMITS, validate_hand_feedback, validate_hand_target
from dexmani_real.robots import commands
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import TactileCalibration, calibrate_tactile
from dexmani_real.utils import configure_logging, logger, next_tick_ns, reject_if, require

HAND_HOME_OUTPUT_LIMIT = 150

SDK_PROTOCOL = {"ethercat": "EtherCAT", "serial": "RS485"}
CONNECT_TIMEOUT_S, CONNECT_POLL_INTERVAL_S = 2.0, 0.02
# 本机原生 SDK 1.4.2 的串口状态和位置请求等满 100 ms 后，丢包也可能返回 0。
# 读可能拿到全零或缓存帧，写不能据此确认。此期限独立于上层的反馈时效和动作截止时间。
SERIAL_REPLY_TIMEOUT_NS = 100_000_000
TACTILE_SENSOR_IDS = (0x11, 0x12, 0x13, 0x14, 0x15)
_TACTILE_OR_CRC_ERRORS = feedback.TACTILE_ERRORS | {feedback.COMMUNICATION_CRC_ERROR_CODE}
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
        self.last_write_ns = self.next_read_ns = 0
        self.home_tor_max = tuple(min(limit, HAND_HOME_OUTPUT_LIMIT) for limit in config.tor_max)
        self.sample = np.zeros(1, dtype=feedback.HAND_STATE_DTYPE)[0]
        feedback.clear_tactile(self.sample)
        self.hold_tor_max: Sequence[int] = config.tor_max
        self.next_warning_ns: dict[tuple[str, bool], int] = {}
        self.control: Any = None
        self.command: Any = None
        self.calibration = TactileCalibration()

    def connect(self, *, cancel_requested) -> feedback.XHandState:
        reject_if(self.control is not None, "XHand already open", RuntimeError)

        from xhand_controller import xhand_control

        reject_if(cancel_requested(), "XHand connection cancelled", commands.OperationCancelled)
        cfg, name = self.cfg, self.cfg.device_name
        self.control = sdk = xhand_control.XHandControl()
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
        self._check_reply("connect", error)

        # 串口设备异步发现，收到首帧有效实测后才能创建位置命令。
        deadline_ns = time.monotonic_ns() + int(CONNECT_TIMEOUT_S * 1e9)
        while time.monotonic_ns() < deadline_ns:
            reject_if(cancel_requested(), "XHand connection cancelled", commands.OperationCancelled)
            if cfg.device_id in sdk.list_hands_id():
                state = self.get_state(deadline_ns=deadline_ns)
                self.command = self._make_command(xhand_control)
                logger.info("XHand %s on %s", cfg.device_id, name)
                return state
            time.sleep(CONNECT_POLL_INTERVAL_S)
        raise XHandError("connect", -1, f"no feedback for device {cfg.device_id} on {name}")

    def disconnect(self):
        if self.control is not None:
            self.control.close_device()
            self.control = self.command = None

    def reset_tactile_sensors(self, cancel_requested) -> dict[int, int]:
        """依次请求各指复位。SDK 返回码不能证明物理零点已校准。"""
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
            if code in _TACTILE_OR_CRC_ERRORS:
                logger.warning("XHand %s unconfirmed: code=%d %s", operation, code, reply.error_message)
            elif code != 0:
                raise XHandError(operation, code, reply.error_message)
        logger.info("五指触觉复位请求结果：%s；未确认物理零点效果。", results)
        return results

    def _serial_reply_timed_out(self, started_ns: int, reply_ns: int) -> bool:
        return self.cfg.comm_type == "serial" and reply_ns - started_ns >= SERIAL_REPLY_TIMEOUT_NS

    def get_state(self, *, deadline_ns=None, tactile_channels=None) -> feedback.XHandState:
        """用 SDK 查询起点标记关节反馈。过期回包中的过流告警仍要记录。"""
        start_ns = time.monotonic_ns()
        reject_if(
            deadline_ns is not None and start_ns >= deadline_ns,
            "XHand feedback deadline expired",
            commands.FeedbackUnavailable,
        )
        error, raw = self.control.read_state(self.cfg.device_id, True)
        reply_ns, code = time.monotonic_ns(), int(error.error_code)
        timed_out, overcurrent = (
            self._serial_reply_timed_out(start_ns, reply_ns),
            code == feedback.OVERCURRENT_WARNING_CODE,
        )
        if code and not overcurrent and code not in _TACTILE_OR_CRC_ERRORS:
            raise XHandError("read", code, error.error_message)

        joint_mask = None
        try:
            boards = (
                None if raw is None or code == feedback.COMMUNICATION_CRC_ERROR_CODE
                else feedback.parse_joint_boards(raw, timed_out=timed_out)
            )
            if boards is None:
                raise XHandError("invalid feedback", code, f"serial_timeout={timed_out}")
            joints, joint_mask = boards
            overcurrent = overcurrent or bool(joint_mask.any())
            qpos = validate_hand_feedback([joint.position for joint in joints])
        finally:
            # 汇总和板卡过流按回包只记一次，位置无效也要保留告警。
            now_ns = time.monotonic_ns()
            fresh = (
                not timed_out
                and now_ns < start_ns + self.cfg.feedback_max_age_ns
                and (deadline_ns is None or now_ns < deadline_ns)
            )
            if overcurrent:
                self._report_overcurrent(
                    "read", error.error_message, code, joint_mask if fresh else None, reply_ns=reply_ns
                )

        if timed_out:
            raise XHandError("read", code, "serial timeout")
        reject_if(not fresh, "XHand feedback expired during read", commands.FeedbackUnavailable)

        channels = self.tactile_channels if tactile_channels is None else tactile_channels
        bias = self.calibration.bias if self.calibration.bias_applied else None
        tactile = dict(feedback.tactile_samples(raw, joints, code, channels, bias)) if channels else {}
        return feedback.XHandState(qpos, start_ns, overcurrent, joint_mask, tactile)

    def send_position(self, target, feedback_timestamp_ns, deadline_ns, check_abort, *, tor_max: Sequence[int]):
        """位置目标只写一次，成功及过流回执均须按期到达。"""
        reject_if(self.command is None, "XHand uninitialized", RuntimeError)
        # 普通目标已校验操作限位，实测位置保持使用额定限位。
        target = validate_hand_target(target, *XHAND_RATED_LIMITS)
        for joint, value, output_limit in zip(self.command.finger_command, target, tor_max, strict=True):
            joint.position, joint.tor_max, joint.mode = float(value), int(output_limit), POSITION_MODE

        deadline_ns = min(deadline_ns, feedback_timestamp_ns + self.cfg.feedback_max_age_ns)
        send_by_ns, next_send_ns = deadline_ns - self.cfg.submission_budget_ns, self.io.next_send_ns.value
        reject_if(next_send_ns >= send_by_ns, "XHand insufficient time for submission", commands.CommandExpired)
        if (delay_ns := next_send_ns - time.monotonic_ns()) > 0:
            check_abort()
            time.sleep(delay_ns / 1e9)

        check_abort()
        write = self.io.write
        if (started_ns := time.monotonic_ns()) >= send_by_ns:
            raise commands.CommandExpired("XHand command expired before SDK submission")
        write.started_ns = started_ns
        self.hold_tor_max, self.io.next_send_ns.value = tor_max, started_ns + MIN_SEND_PERIOD_NS
        try:
            error = self.control.send_command(self.cfg.device_id, self.command)
        finally:
            # 即使写入结果未知，保持也要使用 SDK 调用结束后的实测。
            self.last_write_ns = time.monotonic_ns()

        code = int(error.error_code)
        write.return_code, write.reply_ns = code, self.last_write_ns
        reject_if(code == feedback.COMMUNICATION_CRC_ERROR_CODE, "XHand write CRC", commands.HandCommandUnconfirmed)
        self._check_reply(self.operation, error, write.reply_ns)
        if write.reply_ns >= deadline_ns or self._serial_reply_timed_out(write.started_ns, write.reply_ns):
            raise commands.HandCommandUnconfirmed(f"late XHand reply (code={code})")
        return code

    def _check_reply(self, operation, error, reply_ns=None):
        if error.error_code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent(operation, error.error_message, reply_ns=reply_ns)
        elif error.error_code:
            raise XHandError(operation, int(error.error_code), error.error_message)

    def _report_overcurrent(
        self, operation, message,
        code=feedback.OVERCURRENT_WARNING_CODE, mask=None, *, reply_ns=None,
    ):
        warn_only = self.io.safety.warn_only.value
        if not warn_only:
            self.io.safety.overcurrent.value = True
            self.io.stop.set()

        # 按 SDK 回包时间归属告警，available_ns 单独反映解析与发布延迟。
        now_ns = time.monotonic_ns()
        stamp_ns = now_ns if reply_ns is None else reply_ns
        self.io.warnings.write(
            operation=operation,
            request_id=self.request_id,
            sdk_code=code,
            timestamp_ns=stamp_ns,
            joint_mask=False if mask is None else mask,
        )

        key = operation, bool(warn_only)
        if now_ns >= self.next_warning_ns.get(key, 0):
            self.next_warning_ns[key] = now_ns + 1_000_000_000
            joints = np.flatnonzero(mask).tolist() if mask is not None else []
            logger.warning(
                "XHand %s 过流%s sdk=%s board=%s joints=%s timestamp_ns=%s %s",
                operation, "告警" if warn_only else "已请求停止",
                code, feedback.OVERCURRENT_BOARD_CODE if joints else "unknown",
                joints, stamp_ns, message,
            )

    def _make_command(self, sdk: Any) -> Any:
        command = sdk.HandCommand_t()
        joints, cfg = command.finger_command, self.cfg
        require(len(joints) == HAND_DOF, "wrong XHand joint count")
        for i, joint in enumerate(joints):
            joint.id, joint.kp, joint.ki, joint.kd = i, cfg.kp[i], cfg.ki, cfg.kd
            joint.res0 = joint.res1 = joint.res2 = joint.res3 = 0
        return command

    def read(self, *, deadline_ns=None):
        started_ns = time.monotonic_ns()
        self.io.read_due_ns.value = started_ns + self.cfg.submission_budget_ns
        try:
            state = self.get_state(deadline_ns=deadline_ns)
        finally:
            self.io.read_due_ns.value = 0
        finished_ns = time.monotonic_ns()
        if self.next_read_ns <= finished_ns:
            self.next_read_ns = next_tick_ns(self.next_read_ns or started_ns, FEEDBACK_PERIOD_NS, finished_ns)
        self._publish_feedback(state)

    def _publish_feedback(self, state=None):
        if state is not None:
            state.update_feedback(self.sample)
        self.io.feedback.write(**{key: self.sample[key] for key in self.io.feedback.field_names})

    def hold(self, deadline_ns, check_abort):
        io, cfg, now_ns = self.io, self.cfg, time.monotonic_ns()
        sample_ns, last_write_ns = int(self.sample["timestamp_ns"]), self.last_write_ns
        earliest_ns = max(now_ns, io.next_send_ns.value)
        # 复用的实测必须晚于上次写入，并能覆盖这次保持的完整提交预算。
        if not (
            last_write_ns < sample_ns <= now_ns
            and earliest_ns + cfg.submission_budget_ns < sample_ns + cfg.hold_max_age_ns
        ):
            check_abort()
            read_by_ns = deadline_ns - cfg.submission_budget_ns
            reject_if(
                time.monotonic_ns() + cfg.submission_budget_ns >= read_by_ns,
                "XHand hold budget exhausted",
                commands.CommandExpired,
            )
            self.read(deadline_ns=read_by_ns)
            sample_ns = int(self.sample["timestamp_ns"])
            reject_if(sample_ns <= last_write_ns, "XHand hold feedback stale", commands.FeedbackUnavailable)

        io.safety.require_ready()
        target = np.clip(validate_hand_feedback(self.sample["qpos"]), *XHAND_RATED_LIMITS)
        io.hold_target[:], io.hold_feedback_ns.value = target, sample_ns
        hold_by_ns = min(deadline_ns, sample_ns + cfg.hold_max_age_ns)
        return self.send_position(target, sample_ns, hold_by_ns, check_abort, tor_max=self.hold_tor_max)

    def handle_request(self, op, deadline_ns, stamp, target):
        io, streaming = self.io, op in ("stream", "stream_hold")

        def cancelled():
            # 普通停止中断 stream 和 stream_hold，保留收尾用的 hold。回位由父进程取消。
            return io.cancel.value or io.closing.value or io.emergency.is_set() or (streaming and io.stop.is_set())

        def check_abort():
            reject_if(cancelled(), "XHand operation cancelled", commands.OperationCancelled)

        reject_if(time.monotonic_ns() >= deadline_ns, f"XHand {op} expired before SDK entry", commands.CommandExpired)
        if op != "connect":
            io.safety.require_ready()
        check_abort()

        if op in HOLD_COMMANDS:
            return self.hold(deadline_ns, check_abort)
        if op in ("home", "stream"):
            goal, tor_max = (self.cfg.home_qpos_rad, self.home_tor_max) if op == "home" else (target, self.cfg.tor_max)
            return self.send_position(goal, stamp, deadline_ns, check_abort, tor_max=tor_max)

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        if op == "connect":
            state = self.connect(cancel_requested=lifecycle_cancelled)
            self.next_read_ns = state.timestamp_ns + FEEDBACK_PERIOD_NS
            self._publish_feedback(state)
            return None
        if op == "calibrate":
            feedback.clear_tactile(self.sample)
            self._publish_feedback()
            return calibrate_tactile(self, cancel_requested=lifecycle_cancelled)
        raise ValueError(f"unknown XHand operation {op!r}")

    def run(self, pipe):
        io = self.io
        while not io.closing.value:
            timeout_s = max(0, self.next_read_ns - time.monotonic_ns()) / 1e9 if io.ready.value else 0.005
            if pipe.poll(min(timeout_s, FEEDBACK_PERIOD_NS / 1e9)):
                try:
                    request_id, operation, deadline_ns, feedback_ns, target = pipe.recv()
                except EOFError:
                    pipe.close()
                    return

                result = error = None
                try:
                    self.request_id, self.operation = request_id, operation
                    result = self.handle_request(operation, deadline_ns, feedback_ns, target)
                except Exception as exc:  # noqa: BLE001 -- 保留可传输的 SDK 异常给请求方。
                    error = exc
                finally:
                    self.request_id = 0

                metadata = self.calibration.metadata if operation in ("calibrate", "connect") else None
                pipe.send((request_id, result, error, metadata))
                if operation == "connect" and error is not None:
                    return

            # 每轮只处理一条请求，为反馈采样留出时间。
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= self.next_read_ns:
                self.read()

def run_hand(cfg, channels, io, pipe):
    configure_logging()
    hand = XHand(cfg, tactile_channels=channels, io=io)
    with pipe:
        try:
            hand.run(pipe)
        except BaseException as exc:  # noqa: BLE001 -- owner 异常退出时必须通知臂停止。
            io.closing.value = True  # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
            io.stop.set()
            pipe.send((None, None, exc, None))
        finally:
            error = None
            try:
                hand.disconnect()
            except Exception as exc:
                if pipe.closed:
                    raise
                error = exc
            if not pipe.closed:
                pipe.send((None, "closed", error, None))
