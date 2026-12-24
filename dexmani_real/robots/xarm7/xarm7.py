import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import numpy as np

from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE
from dexmani_real.utils import reject_if

# 低频命令允许较慢回复；set_state 内还会查询状态，需给 3 s 停止等待留余量。
SDK_TIMEOUT_S = 1.0
SDK_STREAM_TIMEOUT_S = 0.020
MOTION_READY_TIMEOUT_NS = 2_000_000_000
MOTION_READY_POLL_S = 0.05
STREAMING_STATES = (0, 1, 2)


def check_sdk_return_code(code: Any, operation: str) -> None:
    reject_if(code != 0, f"{operation} failed with SDK code {code!r}", RuntimeError)


class XArm7:
    def __init__(self, cfg: XArm7Config) -> None:
        self.cfg = cfg
        self.api: Any = None
        self._motion_configured = False

    def connect(self, *, check_abort) -> None:
        check_abort()
        from xarm.wrapper import XArmAPI

        # SDK 的启停提示使用独立 logger；保留控制器告警和错误。
        logging.getLogger("origin.print").setLevel(logging.WARNING)
        self.api = XArmAPI(self.cfg.ip.strip(), is_radian=True, report_type="real")
        check_abort()
        self.api.set_timeout(SDK_TIMEOUT_S)
        reject_if(self.api.axis != ARM_JOINT_SHAPE[0], f"unexpected axis count {self.api.axis}", RuntimeError)

    def stop(self) -> None:
        """SDK 接受停止请求不代表物理停稳。"""
        if self.api is None:
            return  # 启动在 SDK 创建前取消，没有设备调用需要收尾。
        # SDK emergency_stop 丢弃返回码，因此直接检查 set_state(4)。
        check_sdk_return_code(self.api.set_state(4), "stop set_state(4)")

    def close(self) -> None:
        if self.api is None:
            return
        self.api.disconnect()
        self.api = None

    @contextmanager
    def _stream_timeout(self):
        self.api.set_timeout(SDK_STREAM_TIMEOUT_S)
        try:
            yield
        finally:
            self.api.set_timeout(SDK_TIMEOUT_S)

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        reject_if(self.api is None, "xArm offline", RuntimeError)
        # real 上报没有错误码，且 SDK 的关节读取会将控制器错误标志归一化为成功。
        with self._stream_timeout():
            self.check_controller_error()
            code, states = self.api.get_joint_states(is_radian=True, num=2)
        check_sdk_return_code(code, "get_joint_states")
        qpos, qvel = (np.array(value, dtype=np.float64, copy=True) for value in states)
        if any(v.shape != ARM_JOINT_SHAPE or not np.all(np.isfinite(v)) for v in (qpos, qvel)):
            raise RuntimeError("get_joint_states returned invalid qpos/qvel shape or non-finite values")
        return qpos, qvel

    def servo(self, qpos: np.ndarray, *, check_submission: Callable[[], int | None], receipt=None) -> int | None:
        angles = qpos.tolist()
        with self._stream_timeout():
            state, mode = self.api.state, self.api.mode
            reject_if(state not in STREAMING_STATES or mode != 1, f"servo {state=} {mode=}", RuntimeError)
            # SDK 状态读取可能阻塞。最后一次准入和回执使用同一时刻。
            admitted_ns = check_submission()
            if admitted_ns is None:
                return None
            if receipt is not None:
                receipt["servo_started_ns"] = admitted_ns
            code = self.api.set_servo_angle_j(angles=angles, is_radian=True)
            if receipt is not None:
                receipt["servo_returned_ns"] = time.monotonic_ns()
                receipt["servo_ok"] = code == 0
        check_sdk_return_code(code, "set_servo_angle_j")
        return admitted_ns

    def prepare_motion(self, *, check_abort, deadline_ns):
        def configure(command, *args, **kwargs):
            check_abort()
            check_sdk_return_code(command(*args, **kwargs), command.__name__)

        check_abort()
        self.check_controller_error()
        configure(self.api.motion_enable, True)
        configure(self.api.set_mode, 1)
        configure(self.api.set_state, 0)
        if not self._motion_configured:
            cog = list(self.cfg.tcp_load_cog_mm)
            configure(self.api.set_tcp_load, weight=self.cfg.tcp_load_mass_kg, center_of_gravity=cog)
        configure(self.api.set_joint_maxacc, self.cfg.max_joint_acceleration_rad_per_s2, is_radian=True)
        deadline_ns = min(deadline_ns, time.monotonic_ns() + MOTION_READY_TIMEOUT_NS)
        api = self.api
        with self._stream_timeout():
            while time.monotonic_ns() < deadline_ns:
                check_abort()
                code, state = api.get_state()
                check_sdk_return_code(code, "get_state")
                check_abort()
                self.check_controller_error()
                check_abort()
                if time.monotonic_ns() >= deadline_ns:
                    break
                if state in STREAMING_STATES and api.state in STREAMING_STATES and api.mode == 1:
                    self._motion_configured = True
                    return
                time.sleep(MOTION_READY_POLL_S)
        raise TimeoutError(f"xArm prepare timeout, state={api.state}, mode={api.mode}")

    def check_controller_error(self) -> None:
        code, codes = self.api.get_err_warn_code()
        check_sdk_return_code(code, "get_err_warn_code")
        error, warn = codes
        reject_if(error != 0, f"xArm controller error C{error} (warn={warn})", RuntimeError)
