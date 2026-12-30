import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any
import numpy as np
from dexmani_real.configs.real import XArm7Config
from dexmani_real.kinematics.robot_model import ARM_JOINT_SHAPE, validate_feedback
from dexmani_real.utils import reject_if

# set_state 内还会查询状态，低频命令的超时仍须给 3 s 停止等待留余量。
SDK_TIMEOUT_S, SDK_STREAM_TIMEOUT_S = 1.0, 0.020
MOTION_READY_TIMEOUT_NS, MOTION_READY_POLL_S = 2_000_000_000, 0.05
STREAMING_STATES = (0, 1, 2)

def check_sdk_return_code(code: Any, operation: str) -> None:
    reject_if(code != 0, f"{operation} failed with SDK code {code!r}", RuntimeError)

class XArm7:
    def __init__(self, cfg: XArm7Config) -> None:
        self.cfg = cfg
        self._motion_configured = False
        self.api: Any = None

    def connect(self, *, check_abort) -> None:
        check_abort()

        # SDK 会配置日志，延迟到设备子进程连接时再加载。
        from xarm.wrapper import XArmAPI

        logging.getLogger("origin.print").setLevel(logging.WARNING)
        self.api = XArmAPI(self.cfg.ip.strip(), is_radian=True, report_type="real")
        check_abort()
        self.api.set_timeout(SDK_TIMEOUT_S)
        reject_if(self.api.axis != ARM_JOINT_SHAPE[0], f"unexpected axis count {self.api.axis}", RuntimeError)

    def stop(self) -> None:
        reject_if(self.api is None, "xArm stop unconfirmed: offline", RuntimeError)
        check_sdk_return_code(self.api.set_state(4), "stop set_state(4)")
        # set_state 内部的查询结果未随返回码上报。显式短查询，避免再占用一个完整 SDK 超时。
        with self._stream_timeout():
            code, state = self.api.get_state()
        check_sdk_return_code(code, "stop get_state")
        reject_if(state != 4, f"xArm stop unconfirmed: state={state}", RuntimeError)

    def close(self) -> None:
        if self.api is not None:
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
        with self._stream_timeout():
            # real 上报没有错误码，SDK 读取关节也可能掩盖控制器故障。
            self.check_controller_error()
            code, states = self.api.get_joint_states(is_radian=True, num=2)

        check_sdk_return_code(code, "get_joint_states")
        qpos, qvel = (np.array(value, dtype=np.float64, copy=True) for value in states)
        reject_if(
            qvel.shape != ARM_JOINT_SHAPE or not np.isfinite(qvel).all(),
            "invalid joint velocities",
            RuntimeError,
        )
        return validate_feedback("arm", qpos), qvel

    def servo(
        self, qpos: np.ndarray,
        *, check_submission: Callable[[], int | None], receipt=None,
    ) -> int | None:
        angles = qpos.tolist()
        with self._stream_timeout():
            state, mode = self.api.state, self.api.mode
            reject_if(state not in STREAMING_STATES or mode != 1, f"servo {state=} {mode=}", RuntimeError)

            admitted_ns = check_submission()
            if admitted_ns is None:
                return None
            if receipt is not None:
                receipt["servo_started_ns"] = admitted_ns
            code = self.api.set_servo_angle_j(angles=angles, is_radian=True)
            if receipt is not None:
                receipt["servo_returned_ns"], receipt["servo_ok"] = time.monotonic_ns(), code == 0

        check_sdk_return_code(code, "set_servo_angle_j")
        return admitted_ns

    def prepare_motion(self, *, check_abort, deadline_ns):
        def configure(command, *args, **kwargs):
            check_abort()
            check_sdk_return_code(command(*args, **kwargs), command.__name__)

        check_abort()
        self.check_controller_error()

        api = self.api
        for command, value in ((api.motion_enable, True), (api.set_mode, 1), (api.set_state, 0)):
            configure(command, value)
        if not self._motion_configured:
            configure(
                self.api.set_tcp_load,
                weight=self.cfg.tcp_load_mass_kg,
                center_of_gravity=list(self.cfg.tcp_load_cog_mm),
            )
        configure(
            api.set_joint_maxacc,
            np.deg2rad(self.cfg.max_joint_acceleration_deg_per_s2),
            is_radian=True,
        )

        deadline_ns = min(deadline_ns, time.monotonic_ns() + MOTION_READY_TIMEOUT_NS)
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
        sdk_code, controller_codes = self.api.get_err_warn_code()
        check_sdk_return_code(sdk_code, "get_err_warn_code")
        error, warn = controller_codes
        reject_if(error != 0, f"xArm controller error C{error} (warn={warn})", RuntimeError)
