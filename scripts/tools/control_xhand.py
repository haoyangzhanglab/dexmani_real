"""连接 XHand1 并读取设备状态。默认执行 HOME → fist → palm → V → OK → HOME，到位后各停留 1 秒。"""

from __future__ import annotations

import argparse
import logging
import resource
import signal
import sys
import time
from pathlib import Path

import numpy as np

from dexmani_real.config.real import load_config
from dexmani_real.config.xhand import HandConfig
from dexmani_real.robot.commands import (
    FeedbackUnavailable,
    HandWrite,
    OperationCancelled,
)
from dexmani_real.robot.model import (
    HAND_DOF,
    XHAND_TACTILE_SENSOR_FINGER_IDS,
    validate_hand_target,
)
from dexmani_real.robot.xhand.process import XHandProcess
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import sample_is_fresh

logger = logging.getLogger("dexmani_real.tools.control_xhand")

FEEDBACK_POLL_INTERVAL_S = 0.01
CONVERGENCE_SAMPLES = 3
ACTION_TIMEOUT_S = 2.0  # 独立诊断动作预算，不使用组合 HOME 的运动参数。
ACTION_DWELL_S = 1.0

# SDK 关节顺序，单位为度；HOME/palm 沿用当前配置，不裁剪超限姿态。
PRESET_QPOS_DEG = {
    "fist": (
        11.85, 74.58, 40, -3.08, 106.02, 109.5,
        109.75, 107.56, 107.66, 109.5, 109.1, 109.15,
    ),
    "V": (38.32, 90, 52.08, 6.21, 2.6, 5.0, 2.1, 5.0, 109.5, 109.5, 109.5, 109.23),
    # 简化 OK：拇指、食指轻弯，其余手指张开，远端关节保留配置要求的 5° 下限。
    "OK": (49.0, 43.0, 48.0, 0.0, 48.0, 48.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0),
}


def action_sequence(config: HandConfig, *, read_only: bool = False) -> list[tuple[str, np.ndarray]]:
    if not config.enabled:
        raise ValueError("hand.enabled=False; enable the hand in CONFIG.hand first")
    config.validate()
    if read_only:
        return []
    home = config.home_qpos_rad
    targets = {}
    for name, degrees in PRESET_QPOS_DEG.items():
        try:
            targets[name] = validate_hand_target(np.deg2rad(degrees), config.qpos_min_rad, config.qpos_max_rad)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return [
        ("HOME", home), ("fist", targets["fist"]), ("palm", home.copy()),
        ("V", targets["V"]), ("OK", targets["OK"]), ("HOME", home.copy()),
    ]


class XHandDiagnostic(XHandProcess):
    """只编排诊断与姿态序列；通信、状态解析和停止复用包内驱动。"""

    def __init__(self, config: HandConfig, *, cancel_requested=lambda: False) -> None:
        super().__init__(config)
        self.cancel_requested = cancel_requested
        self.hold_required = False

    def check_active(self, deadline_ns: int | None = None) -> int:
        """检查取消及固定期限，并返回本次检查的时刻。"""
        if self.cancel_requested():
            raise OperationCancelled("XHand action sequence interrupted")
        now_ns = time.monotonic_ns()
        if deadline_ns is not None and now_ns >= deadline_ns:
            raise TimeoutError("XHand feedback/action deadline expired")
        return now_ns

    def print_device_info(self) -> None:
        software, (code, version), (info_code, fields), hand_type = self.device_info()
        print("\nSDK versions")
        print(f"  Software SDK: {software}")
        if code == 0:
            print(f"  Hardware SDK: {version}")
        else:
            print(f"  Hardware SDK unavailable (error_code={code})")

        print("\nDevice info")
        if fields is None:
            print(f"  Device info unavailable (error_code={info_code})")
            return
        serial_number, hand_id, ev_hand = fields
        print(f"  serial_number: {serial_number}")
        print(f"  hand_id:       {hand_id}")
        print(f"  ev_hand:       {ev_hand}")
        code, value = hand_type
        if code == 0:
            print(f"  hand_type:     {value}")
        else:
            print(f"  hand_type unavailable (error_code={code})")

    def read_fresh_state(self, *, action_deadline_ns: int | None = None) -> np.void:
        """等待 owner 的有效周期反馈，沿用反馈和动作中较早的期限。"""
        deadline_ns = time.monotonic_ns() + int(self.cfg.feedback_max_age_s * 1e9)
        if action_deadline_ns is not None:
            deadline_ns = min(deadline_ns, action_deadline_ns)
        while True:
            state = self.latest_feedback()[0]
            now_ns = self.check_active(deadline_ns)
            if int(state["timestamp_ns"]) > self.last_read_crc_ns and sample_is_fresh(
                state["timestamp_ns"], self.cfg.feedback_max_age_s, now_ns,
            ):
                return state
            time.sleep(min(FEEDBACK_POLL_INTERVAL_S, (deadline_ns - now_ns) / 1e9))

    def execute_action(self, target: np.ndarray) -> None:
        """执行 action_sequence 已校验的内部目标，提交后以实测反馈确认到位。"""
        deadline_ns = time.monotonic_ns() + int(ACTION_TIMEOUT_S * 1e9)
        state = self.read_fresh_state(action_deadline_ns=deadline_ns)
        stamp = int(state["timestamp_ns"])
        feedback_deadline_ns = stamp + int(self.cfg.feedback_max_age_s * 1e9)
        writes: list[HandWrite] = []
        try:
            code = self.send_position(
                target, tor_max=self.cfg.tor_max, feedback_timestamp_ns=stamp,
                deadline_ns=min(deadline_ns, feedback_deadline_ns),
                check_abort=self.check_active, writes=writes,
            )
        finally:
            if writes:
                self.hold_required = True
        if code != 0:
            raise FeedbackUnavailable(f"XHand diagnostic position submission returned a warning (SDK code={code})")
        last_sample_ns = time.monotonic_ns()
        print("  Position submission confirmed; checking measured convergence")
        tolerance_rad = np.deg2rad(self.cfg.home_tolerance_deg)
        consecutive = 0
        while True:
            state = self.read_fresh_state(action_deadline_ns=deadline_ns)
            stamp = int(state["timestamp_ns"])
            if stamp > last_sample_ns:
                last_sample_ns = stamp
                error_rad = float(np.max(np.abs(state["qpos"] - target)))
                consecutive = consecutive + 1 if error_rad <= tolerance_rad else 0
                if consecutive >= CONVERGENCE_SAMPLES:
                    self.check_active(deadline_ns)
                    print(f"  Measured target reached; max error={np.rad2deg(error_rad):.3f} deg")
                    return
            time.sleep(FEEDBACK_POLL_INTERVAL_S)

    def dwell(self) -> None:
        """到位后停留期间继续读取反馈，及时暴露通信故障。"""
        deadline_ns = time.monotonic_ns() + int(ACTION_DWELL_S * 1e9)
        while time.monotonic_ns() < deadline_ns:
            self.read_fresh_state()
            remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining_s > 0:
                time.sleep(min(FEEDBACK_POLL_INTERVAL_S, remaining_s))
        self.check_active()

    def stop_action(self) -> None:
        if not self.hold_required:
            return
        # 取消后仍查询反馈，用实测位置完成保持收尾。
        frame = self.get_state()
        code = self.hold(frame[0], tor_max=self.cfg.tor_max) if frame is not None else None
        if code is None:
            raise FeedbackUnavailable("XHand diagnostic position hold not confirmed")
        self.hold_required = False
        if code:
            logger.warning("XHand diagnostic hold acknowledged with overcurrent warning (SDK code=%d)", code)
        else:
            print("  Position hold acknowledged by SDK")


def print_initial_state(state: np.void, finger_id: int) -> None:
    print(f"\nInitial feedback (finger {finger_id})")
    print("  joint positions (deg, SDK ids 0..11):", np.rad2deg(state["qpos"]).round(3).tolist())
    if finger_id not in XHAND_TACTILE_SENSOR_FINGER_IDS:
        print(f"  joint {finger_id} has no tactile sensor")
        return
    index = XHAND_TACTILE_SENSOR_FINGER_IDS.index(finger_id)
    aggregate = state["tactile_aggregate"][index]
    if np.isfinite(aggregate).all():
        print("  tactile aggregate (SDK / 255):", aggregate.tolist())
    else:
        print("  tactile aggregate (SDK / 255): unavailable")
    dense = state["tactile_dense"][index]
    if np.isfinite(dense).all():
        print(f"  tactile dense (SDK / 255): points={len(dense)} max_abs={np.abs(dense).max():.3f}")
    else:
        print("  tactile dense (SDK / 255): unavailable")


def run_hardware_session(config: HandConfig, *, finger_id: int, read_only: bool) -> int:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    actions = action_sequence(config, read_only=read_only)
    configure_logging()
    interrupted_signal = None
    cleaning_up = False

    def request_interrupt(signum, _):
        nonlocal interrupted_signal
        interrupted_signal = signum
        if not cleaning_up:
            raise OperationCancelled("XHand action sequence interrupted")

    hand = XHandDiagnostic(config, cancel_requested=lambda: interrupted_signal is not None)
    previous_handlers = {
        signum: signal.signal(signum, request_interrupt)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    result = 0
    try:
        hand.check_active()
        initial = hand.connect(cancel_requested=hand.cancel_requested)
        hand.check_active()
        print_initial_state(initial[0], finger_id)
        hand.print_device_info()
        for name, target in actions:
            print(f"\n  -> {name} (degrees): {np.rad2deg(target).round(3).tolist()}")
            hand.execute_action(target)
            hand.dwell()
    except OperationCancelled as exc:
        print("\nSequence interrupted; stopping any attempted action before closing")
        if interrupted_signal is None:
            print(str(exc), file=sys.stderr)
            result = 2
    except Exception:
        logger.exception("XHand diagnostic failed")
        result = 2
    finally:
        cleaning_up = True
        try:
            for stage, operation in (("stop", hand.stop_action), ("disconnect", hand.disconnect)):
                try:
                    operation()
                except Exception:
                    logger.exception("XHand %s failed; device cleanup unconfirmed", stage)
                    result = 2
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    return result or (128 + interrupted_signal if interrupted_signal is not None else 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="可信 Python 实验配置，仅使用 CONFIG.hand"
    )
    parser.add_argument(
        "--finger-id", type=int, choices=range(HAND_DOF), default=5,
        help="显示指定 SDK 关节的触觉；带传感器的关节为 2、5、7、9、11",
    )
    parser.add_argument(
        "--read-only", action="store_true",
        help="连接设备，读取设备信息和反馈后断开，跳过诊断姿态序列。",
    )
    parser.add_argument(
        "--print-config", action="store_true", help="打印手部配置，不连接硬件"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config).hand
        if args.print_config:
            print(config)
            return 0
        return run_hardware_session(config, finger_id=args.finger_id, read_only=args.read_only)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
