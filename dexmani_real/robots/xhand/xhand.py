import time
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import Any
import numpy as np
from dexmani_real.configs.real import FEEDBACK_PERIOD_NS, MAX_COMMAND_HZ, XHandConfig
from dexmani_real.kinematics.robot_model import HAND_DOF, RATED_LIMITS, validate_feedback, validate_hand_target
from dexmani_real.robots.errors import CommandExpired, FeedbackUnavailable, HandCommandUnconfirmed, OperationCancelled, RobotError
from dexmani_real.robots.xhand import feedback
from dexmani_real.robots.xhand.protocol import HOLD_COMMANDS, POSITION_COMMANDS, HandChannels
from dexmani_real.robots.xhand.tactile_calibration import calibrate_tactile
from dexmani_real.utils import configure_logging, logger, next_tick_ns, reject_if, require

HAND_HOME_OUTPUT_LIMIT = 150

SDK_PROTOCOL = {"ethercat": "EtherCAT", "serial": "RS485"}
CONNECT_TIMEOUT_S, CONNECT_POLL_INTERVAL_S = 2.0, 0.02
# 串口超时可能仍返回成功码，读写都要检查耗时。
SERIAL_REPLY_TIMEOUT_NS = 100_000_000
TACTILE_SENSOR_IDS = (0x11, 0x12, 0x13, 0x14, 0x15)
POSITION_MODE = 3

# 按相邻两次 SDK 调用的起点限频（XHAND 1 手册 5.2）。
MIN_SEND_PERIOD_NS = ceil(1e9 / MAX_COMMAND_HZ)

class XHandError(RobotError):
    def __str__(self) -> str:
        operation, code, message = self.args
        return f"XHand {operation} failed: code={code} msg={message}"

class XHand:
    def __init__(self, config: XHandConfig, io: HandChannels):
        self.cfg = config
        self.io = io

        self.request_id = 0
        self.last_write_ns = 0
        self.next_read_ns: int
        self.home_tor_max = tuple(min(limit, HAND_HOME_OUTPUT_LIMIT) for limit in config.tor_max)
        self.sample = np.zeros(1, dtype=io.feedback.dtype)[0]
        self.hold_tor_max: Sequence[int] = config.tor_max
        self.next_warning_ns = 0

        self.control: Any = None
        self.command: Any = None
        self.fingers: list[Any] = []

    def connect(self, *, cancel_requested) -> dict:
        reject_if(self.control is not None, "XHand already open", RuntimeError)

        from xhand_controller import xhand_control

        reject_if(cancel_requested(), "XHand connection cancelled", OperationCancelled)
        cfg = self.cfg
        device = cfg.device_name
        self.control = sdk = xhand_control.XHandControl()
        if device is None:
            devices = sdk.enumerate_devices(SDK_PROTOCOL[cfg.comm_type])
            if len(devices) != 1:
                raise XHandError("connect", -2, f"set hand.device_name, found {devices}")
            device = devices[0]

        if cfg.comm_type == "serial":
            require(Path(device).is_char_device(), f"invalid serial port {device}")
            error = sdk.open_serial(device, cfg.baudrate)
        else:
            error = sdk.open_ethercat(device)
        self._check_reply("connect", error)

        # 串口设备异步发现，收到首帧有效实测后才能创建位置命令。
        deadline_ns = time.monotonic_ns() + int(CONNECT_TIMEOUT_S * 1e9)
        while time.monotonic_ns() < deadline_ns:
            reject_if(cancel_requested(), "XHand connection cancelled", OperationCancelled)
            if cfg.device_id in sdk.list_hands_id():
                info = self._device_info(cancel_requested)
                self.get_state(deadline_ns=deadline_ns)
                if not self.io.read_only:
                    self.command = self._make_command(xhand_control)
                logger.info("XHand %s on %s", cfg.device_id, device)
                return info
            time.sleep(CONNECT_POLL_INTERVAL_S)
        raise XHandError("connect", -1, f"no feedback for device {cfg.device_id} on {device}")

    def _device_info(self, cancel_requested):
        sdk, device_id = self.control, self.cfg.device_id
        info = {"device_id": device_id, "sdk_version": sdk.get_sdk_version()}
        for name, query, args in (
            ("hand_type", sdk.get_hand_type, ()),
            ("serial_number", sdk.get_serial_number, ()),
            ("palm_version", sdk.read_version, (0x80 | device_id,)),
        ):
            reject_if(cancel_requested(), "XHand connection cancelled", OperationCancelled)
            start_ns = time.monotonic_ns()
            error, value = query(device_id, *args)
            if error.error_code == feedback.OVERCURRENT_WARNING_CODE:
                self._report_overcurrent(name)
                self.io.safety.require_ready()
            if error.error_code or self._serial_reply_timed_out(start_ns, time.monotonic_ns()):
                logger.warning("XHand %s unavailable (code=%s)", name, error.error_code)
                value = ""
            info[name] = value

        if not self.io.read_only:
            side = str(info["hand_type"]).strip().lower()
            require(
                side in ("r", "right", "right hand", "右手"),
                f"无法确认 XHand 为右手，hand_type={side!r}", RobotError,
            )
        return info

    def disconnect(self):
        if self.control is not None:
            self.control.close_device()
            self.control = self.command = None

    def reset_tactile_sensors(self, cancel_requested) -> None:
        reject_if(self.io.read_only, "只读模式下无法清零 XHand", RobotError)
        for sensor_id in TACTILE_SENSOR_IDS:
            reject_if(cancel_requested(), "XHand tactile reset cancelled", OperationCancelled)
            operation = f"tactile reset sensor=0x{sensor_id:02x}"
            start_ns = time.monotonic_ns()
            reply = self.control.reset_sensor(self.cfg.device_id, sensor_id)
            reply_ns = time.monotonic_ns()
            self._check_reply(operation, reply, reply_ns)
            self.io.safety.require_ready()
            if self._serial_reply_timed_out(start_ns, reply_ns):
                raise XHandError(operation, reply.error_code, "serial timeout")

    def _serial_reply_timed_out(self, started_ns: int, reply_ns: int) -> bool:
        return self.cfg.comm_type == "serial" and reply_ns - started_ns >= SERIAL_REPLY_TIMEOUT_NS

    def get_state(self, *, deadline_ns=None) -> int:
        """以查询起点标记反馈，返回本次汇总码。触觉错误统一为指尖板码。"""
        start_ns = time.monotonic_ns()
        reject_if(
            deadline_ns is not None and start_ns >= deadline_ns,
            "XHand feedback deadline expired",
            FeedbackUnavailable,
        )
        error, raw = self.control.read_state(self.cfg.device_id, True)
        reply_ns = time.monotonic_ns()
        code = error.error_code
        timed_out = self._serial_reply_timed_out(start_ns, reply_ns)
        overcurrent = code == feedback.OVERCURRENT_WARNING_CODE

        # SDK 汇总码映射为指尖板码。通信 CRC 等故障直接拒绝整帧。
        board_code = feedback.TACTILE_BOARD_CODES.get(code, code)
        if code and not overcurrent and board_code not in feedback.TACTILE_BOARD_CODES.values():
            raise XHandError("read", code, error.error_message)

        joint_mask = None
        try:
            boards = feedback.parse_joint_boards(raw, timed_out=timed_out) if raw is not None else None
            if boards is None:
                raise XHandError("invalid feedback", code, f"serial_timeout={timed_out}")

            joints, joint_mask = boards
            overcurrent = overcurrent or bool(joint_mask.any())
            qpos = validate_feedback("hand", [joint.position for joint in joints])
        finally:
            # 汇总和板卡过流按回包只记一次，位置无效也要保留告警。
            now_ns = time.monotonic_ns()
            fresh = (
                not timed_out
                and now_ns < start_ns + self.cfg.feedback_max_age_ns
                and (deadline_ns is None or now_ns < deadline_ns)
            )
            if overcurrent:
                self._report_overcurrent("read", code, joint_mask if fresh else None, reply_ns=reply_ns)

        if timed_out:
            raise XHandError("read", code, "serial timeout")
        reject_if(not fresh, "XHand feedback expired during read", FeedbackUnavailable)

        frame = self.sample
        frame["qpos"], frame["timestamp_ns"], frame["reply_ns"] = qpos, start_ns, reply_ns
        frame["overcurrent"], frame["overcurrent_joint_mask"] = overcurrent, joint_mask
        frame["current_ma"] = [j.torque for j in joints]
        frame["temperature_raw"] = [j.temperature for j in joints]
        frame["commboard_err"] = [j.commboard_err for j in joints]
        frame["jointboard_err"] = [j.jonitboard_err for j in joints]  # SDK 字段拼写
        frame["tipboard_err"] = [j.tipboard_err for j in joints]
        if self.io.tactile_channels:
            feedback.update_tactile(frame, raw.sensor_data, board_code, self.io.tactile_channels)
        return board_code

    def send_position(self, op, target, feedback_ns, deadline_ns, check_abort):
        """位置目标只写一次，成功及过流回执均须按期到达。"""
        reject_if(self.command is None, "XHand uninitialized", RuntimeError)
        if op in HOLD_COMMANDS:
            target, feedback_ns = self._hold_target(deadline_ns, check_abort)
            limits = RATED_LIMITS["hand"]
            tor_max = self.hold_tor_max
            max_age_ns = self.cfg.hold_max_age_ns
        else:
            max_age_ns = self.cfg.feedback_max_age_ns
            limits = self.cfg.qpos_min_rad, self.cfg.qpos_max_rad
            tor_max = self.cfg.tor_max
            if op == "home":
                target, tor_max = self.cfg.home_qpos_rad, self.home_tor_max

        target = validate_hand_target(target, *limits)
        for joint, value, output_limit in zip(self.fingers, target, tor_max, strict=True):
            joint.position, joint.tor_max = float(value), output_limit
        # pybind 取出的数组可能是副本，必须整体写回。
        self.command.finger_command = self.fingers

        deadline_ns = min(deadline_ns, feedback_ns + max_age_ns)
        send_by_ns = deadline_ns - self.cfg.submission_budget_ns
        next_send_ns = self.io.next_send_ns.value
        reject_if(next_send_ns >= send_by_ns, "XHand insufficient time for submission", CommandExpired)
        delay_ns = next_send_ns - time.monotonic_ns()
        if delay_ns > 0:
            check_abort()
            time.sleep(delay_ns / 1e9)

        check_abort()
        write = self.io.write
        started_ns = time.monotonic_ns()
        if started_ns >= send_by_ns:
            raise CommandExpired("XHand command expired before SDK submission")

        write.started_ns = started_ns
        self.hold_tor_max, self.io.next_send_ns.value = tor_max, started_ns + MIN_SEND_PERIOD_NS
        try:
            error = self.control.send_command(self.cfg.device_id, self.command)
        finally:
            # 即使写入结果未知，保持也要使用 SDK 调用结束后的实测。
            reply_ns = self.last_write_ns = time.monotonic_ns()

        code = error.error_code
        write.return_code, write.reply_ns = code, reply_ns
        reject_if(
            code == feedback.COMMUNICATION_CRC_ERROR_CODE,
            "XHand write CRC",
            HandCommandUnconfirmed,
        )
        self._check_reply(op, error, reply_ns)
        if reply_ns >= deadline_ns or self._serial_reply_timed_out(started_ns, reply_ns):
            raise HandCommandUnconfirmed(f"late XHand reply (code={code})")
        return code

    def _check_reply(self, operation, error, reply_ns=None):
        code = error.error_code
        if code == feedback.OVERCURRENT_WARNING_CODE:
            self._report_overcurrent(operation, reply_ns=reply_ns)
        elif code:
            raise XHandError(operation, code, error.error_message)

    def _report_overcurrent(
        self, operation, code=feedback.OVERCURRENT_WARNING_CODE, mask=None,
        *, reply_ns=None,
    ):
        safety = self.io.safety
        now_ns = time.monotonic_ns()
        stamp_ns = now_ns if reply_ns is None else reply_ns
        # 准备阶段收到的回包可能到控制开始后才完成解析。
        start_ns = safety.warn_since_ns.value
        warn_only = 0 < start_ns <= stamp_ns and not self.io.stop.is_set()
        first_stop = not warn_only and not safety.overcurrent.value
        if not warn_only:
            safety.overcurrent.value = True
            self.io.stop.set()

        self.io.warnings.write(
            operation=operation,
            request_id=self.request_id,
            sdk_code=code,
            timestamp_ns=stamp_ns,
            joint_mask=False if mask is None else mask,
        )

        if first_stop or now_ns >= self.next_warning_ns:
            self.next_warning_ns = now_ns + 1_000_000_000
            logger.warning("XHand %s 过流%s (sdk=%s)", operation, "告警" if warn_only else "已请求停止", code)

    def _make_command(self, sdk: Any) -> Any:
        command = sdk.HandCommand_t()
        joints, cfg = command.finger_command, self.cfg
        require(len(joints) == HAND_DOF, "wrong XHand joint count")
        for i, joint in enumerate(joints):
            joint.id, joint.kp, joint.ki, joint.kd = i, cfg.kp[i], cfg.ki, cfg.kd
            joint.mode = POSITION_MODE
            joint.res0 = joint.res1 = joint.res2 = joint.res3 = 0
        self.fingers = joints
        return command

    def read(self, *, deadline_ns=None):
        self.io.read_due_ns.value = time.monotonic_ns() + self.cfg.submission_budget_ns
        try:
            self.get_state(deadline_ns=deadline_ns)
        finally:
            self.io.read_due_ns.value = 0

        finished_ns = time.monotonic_ns()
        if self.next_read_ns <= finished_ns:
            self.next_read_ns = next_tick_ns(self.next_read_ns, FEEDBACK_PERIOD_NS, finished_ns)
        self.io.feedback.write(self.sample)

    def _hold_target(self, deadline_ns, check_abort):
        io, cfg = self.io, self.cfg
        now_ns = time.monotonic_ns()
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
                CommandExpired,
            )
            self.read(deadline_ns=read_by_ns)
            sample_ns = int(self.sample["timestamp_ns"])
            reject_if(sample_ns <= last_write_ns, "XHand hold feedback stale", FeedbackUnavailable)

        io.safety.require_ready()
        # 设备读端已校验实测容差，保持目标仍需收回到额定限位。
        target = np.clip(self.sample["qpos"], *RATED_LIMITS["hand"])
        io.hold_target[:], io.hold_feedback_ns.value = target, sample_ns
        return target, sample_ns

    def handle_request(self, op, deadline_ns, stamp, target):
        io = self.io
        streaming = op in ("stream", "stream_hold")

        def cancelled():
            # 普通停止仍需执行收尾 hold，回位由父进程取消。
            return (
                io.cancel.value
                or io.closing.value
                or io.emergency.is_set()
                or (streaming and io.stop.is_set())
            )

        def check_abort():
            reject_if(cancelled(), "XHand operation cancelled", OperationCancelled)

        reject_if(
            time.monotonic_ns() >= deadline_ns,
            f"XHand {op} expired before SDK entry",
            CommandExpired,
        )
        if op != "connect":
            reject_if(io.read_only, "XHand 只读诊断禁止下发动作或清零", RobotError)
            io.safety.require_ready()
        check_abort()

        if op in POSITION_COMMANDS:
            return self.send_position(
                op, target,
                feedback_ns=stamp,
                deadline_ns=deadline_ns,
                check_abort=check_abort,
            )

        def lifecycle_cancelled():
            return cancelled() or time.monotonic_ns() >= deadline_ns

        if op == "connect":
            info = self.connect(cancel_requested=lifecycle_cancelled)
            self.next_read_ns = int(self.sample["timestamp_ns"]) + FEEDBACK_PERIOD_NS
            io.feedback.write(self.sample)
            return info
        if op == "calibrate":
            calibration = calibrate_tactile(self, cancel_requested=lifecycle_cancelled)
            if calibration is not None:
                io.feedback.write(self.sample)
            return calibration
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
                    self.request_id = request_id
                    result = self.handle_request(operation, deadline_ns, feedback_ns, target)
                except Exception as exc:  # noqa: BLE001
                    # 让请求方区分 SDK 报错和回执丢失。
                    error = exc
                finally:
                    self.request_id = 0

                pipe.send((request_id, result, error))
                if operation == "connect" and error is not None:
                    return

            # 每轮只处理一条请求，为反馈采样留出时间。
            if io.ready.value and not io.closing.value and time.monotonic_ns() >= self.next_read_ns:
                self.read()

def run_hand(cfg, io, pipe):
    configure_logging()
    hand = XHand(cfg, io)
    with pipe:
        try:
            hand.run(pipe)
        except BaseException as exc:  # noqa: BLE001 -- owner 异常退出时必须通知臂停止。
            io.closing.value = True  # 臂恢复时会清除普通停止信号，先永久拒绝新请求。
            io.stop.set()
            pipe.send((None, None, exc))
        finally:
            error = None
            try:
                hand.disconnect()
            except Exception as exc:
                if pipe.closed:
                    raise
                error = exc
            if not pipe.closed:
                pipe.send((None, "closed", error))
