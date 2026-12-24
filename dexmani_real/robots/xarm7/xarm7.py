"""xArm7 SDK 连接、反馈与伺服指令。仅机械臂控制进程持有连接。"""

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from dexmani_real.configs.devices.xarm7 import XArm7Config
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE

# 低频命令允许较慢回复；set_state 内还会查询状态，需给 3 s 停止等待留余量。
SDK_TIMEOUT_S = 1.0
SDK_STREAM_TIMEOUT_S = 0.020
MOTION_READY_TIMEOUT_NS = 2_000_000_000
MOTION_READY_POLL_S = 0.05
STREAMING_STATES = (0, 1, 2)

CONTROLLER_ERROR_HELP: dict[int, str] = {
    1: "Emergency Stop button pressed",
    2: "control box emergency input active",
    3: "three-state switch emergency stop active",
    10: "servo motor error",
    21: "kinematic error",
    22: "self-collision error",
    23: "joints angle exceed limit",
    24: "speed exceeds limit",
    31: "collision caused abnormal current",
}


def check_sdk_return_code(code: Any, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"{operation} failed with SDK code {code!r}")


def describe_controller_error(code: int) -> str:
    code = int(code)
    if 11 <= code <= 17:
        return f"servo motor {code - 10} error"
    return CONTROLLER_ERROR_HELP.get(code, "controller error")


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
        self._motion_configured = False
        self.api = XArmAPI(self.cfg.ip.strip(), is_radian=True, report_type="real")
        check_abort()
        self.api.set_timeout(SDK_TIMEOUT_S)
        if self.api.axis != ARM_JOINT_SHAPE[0]:
            raise RuntimeError(f"device reports {self.api.axis} axes, expected {ARM_JOINT_SHAPE[0]}")

    def stop(self) -> None:
        """SDK 接受停止请求不代表物理停稳。"""
        if self.api is None:
            return  # 启动在 SDK 创建前取消，没有设备调用需要收尾。
        # SDK emergency_stop 丢弃返回码，因此直接检查 set_state(4)。
        code = self.api.set_state(4)
        check_sdk_return_code(code, "stop set_state(4)")

    def close(self) -> None:
        if self.api is None:
            return
        self.api.disconnect()
        self.api = None

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self.api is None:
            raise RuntimeError("xArm feedback unavailable before SDK connection")
        # real 上报没有错误码，且 SDK 的关节读取会将控制器错误标志归一化为成功。
        self.api.set_timeout(SDK_STREAM_TIMEOUT_S)
        try:
            self.check_controller_error()
            code, states = self.api.get_joint_states(is_radian=True, num=2)
        finally:
            self.api.set_timeout(SDK_TIMEOUT_S)
        check_sdk_return_code(code, "get_joint_states")
        qpos, qvel = (np.array(value, dtype=np.float64, copy=True) for value in states)
        if any(v.shape != ARM_JOINT_SHAPE or not np.all(np.isfinite(v)) for v in (qpos, qvel)):
            raise RuntimeError("get_joint_states returned invalid qpos/qvel shape or non-finite values")
        return qpos, qvel

    def servo(self, qpos: np.ndarray, *, check_submission: Callable[[], int | None], receipt=None) -> int | None:
        """写入前由 owner 检查本次运动，返回通过检查的主机单调时刻。"""
        angles = qpos.tolist()
        self.api.set_timeout(SDK_STREAM_TIMEOUT_S)
        try:
            state, mode = self.api.state, self.api.mode
            if state not in STREAMING_STATES or mode != 1:
                raise RuntimeError(f"xArm is not in streaming state (cached state={state}, mode={mode})")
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
        finally:
            self.api.set_timeout(SDK_TIMEOUT_S)
        if code != 0:
            raise RuntimeError(
                f"servo failed with SDK code {code!r} (cached state={self.api.state}, mode={self.api.mode})"
            )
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
            configure(
                self.api.set_tcp_load,
                weight=self.cfg.tcp_load_mass_kg,
                center_of_gravity=list(self.cfg.tcp_load_cog_mm),
            )
        configure(self.api.set_joint_maxacc, self.cfg.max_joint_acceleration_rad_per_s2, is_radian=True)
        self._wait_streaming_ready(
            check_abort=check_abort, deadline_ns=min(deadline_ns, time.monotonic_ns() + MOTION_READY_TIMEOUT_NS)
        )
        # 静态参数只在本 SDK 会话首次完整准备成功后复用。
        self._motion_configured = True

    def _wait_streaming_ready(self, *, check_abort, deadline_ns):
        """仅在开始运动前主动确认，伺服期间仍使用异步状态门禁。"""

        def remaining_s():
            check_abort()
            remaining_ns = deadline_ns - time.monotonic_ns()
            if remaining_ns <= 0:
                raise TimeoutError(
                    f"xArm streaming readiness timed out (cached state={self.api.state}, mode={self.api.mode})"
                )
            return remaining_ns / 1e9

        while True:
            self.api.set_timeout(min(SDK_STREAM_TIMEOUT_S, remaining_s()))
            try:
                code, state = self.api.get_state()
                check_sdk_return_code(code, "get_state during motion preparation")
                self.api.set_timeout(min(SDK_STREAM_TIMEOUT_S, remaining_s()))
                self.check_controller_error()
            finally:
                self.api.set_timeout(SDK_TIMEOUT_S)
            wait_s = min(MOTION_READY_POLL_S, remaining_s())
            # 同步查询更新 SDK 缓存后，异步上报可能再次覆盖状态。
            if state in STREAMING_STATES and self.api.state in STREAMING_STATES and self.api.mode == 1:
                return
            time.sleep(wait_s)

    def check_controller_error(self) -> None:
        code, codes = self.api.get_err_warn_code()
        check_sdk_return_code(code, "get_err_warn_code")
        error, warn = codes
        if error != 0:
            raise RuntimeError(f"xArm controller error C{error} (warn={warn}): {describe_controller_error(error)}")
