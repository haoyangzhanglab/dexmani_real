"""检查 XHand 关节与触觉反馈。仅 --move 会驱动手部执行 HOME → fist → palm → V → OK → HOME。"""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import load_config
from dexmani_real.configs.xhand import HandConfig
from dexmani_real.devices.commands import FeedbackUnavailable, HandWrite, OperationCancelled, RobotError
from dexmani_real.devices.hand.feedback import TACTILE_CHANNELS, TACTILE_JOINT_IDS, TACTILE_SCALE_DIVISOR
from dexmani_real.devices.hand.process import XHandProcess, cancel_check
from dexmani_real.devices.hand.standstill import HAND_STABLE_SAMPLES
from dexmani_real.geometry.robot_model import validate_hand_target
from dexmani_real.runtime.lifecycle import run_session_cli
from dexmani_real.utils.log import configure_logging
from dexmani_real.utils.timing import sample_is_fresh

ACTION_TIMEOUT_NS = 2_000_000_000
DWELL_NS = 1_000_000_000

# 沿用 control_xhand.py 的手势，按 SDK 关节编号排列，单位为度。
PRESET_QPOS_DEG = {
    "fist": (11.85, 74.58, 40, -3.08, 106.02, 109.5, 109.75, 107.56, 107.66, 109.5, 109.1, 109.15),
    "V": (38.32, 90, 52.08, 6.21, 2.6, 5.0, 2.1, 5.0, 109.5, 109.5, 109.5, 109.23),
    "OK": (49.0, 43.0, 48.0, 0.0, 48.0, 48.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0),
}


def action_sequence(config: HandConfig) -> list[tuple[str, np.ndarray]]:
    """连接前校验整套动作。HOME 和 palm 使用已校验的配置姿态。"""
    home = config.home_qpos_rad
    targets = {"HOME": home, "palm": home}
    for name, degrees in PRESET_QPOS_DEG.items():
        try:
            targets[name] = validate_hand_target(np.deg2rad(degrees), config.qpos_min_rad, config.qpos_max_rad)
        except ValueError as exc:
            raise ValueError(f"{name} 超出手部操作范围，{exc}") from exc
    return [(name, targets[name]) for name in ("HOME", "fist", "palm", "V", "OK", "HOME")]


def print_feedback(frame, finger_id: int | None) -> None:
    print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
    for channel in TACTILE_CHANNELS:
        stamps = frame[f"tactile_{channel}_timestamp_ns"]
        valid = [joint for joint, stamp in zip(TACTILE_JOINT_IDS, stamps, strict=True) if stamp]
        print(f"{channel} 有触觉反馈的关节", valid)
    if finger_id is None:
        return
    index = TACTILE_JOINT_IDS.index(finger_id)
    force = frame["tactile_aggregate"][index]
    dense = frame["tactile_dense"][index]
    units = f"(SDK / {TACTILE_SCALE_DIVISOR:g})"
    print(f"关节 {finger_id} 合力 {units}", force.tolist() if np.isfinite(force).all() else "不可用")
    if np.isfinite(dense).all():
        print(f"分布力 {len(dense)} 点，最大绝对值 {np.abs(dense).max():.3f} {units}")


def next_feedback(
    hand: XHandProcess, check_abort, *, after_ns: int = 0, deadline_ns: int | None = None
) -> tuple[int, np.ndarray]:
    """只接纳指定时间和最近读 CRC 之后的新查询，等待有界。"""
    age = hand.cfg.feedback_max_age_s
    expires_ns = (after_ns or time.monotonic_ns()) + int(age * 1e9)
    while True:
        check_abort()
        frame = hand.latest_feedback()[0]
        now = time.monotonic_ns()
        if deadline_ns is not None and now >= deadline_ns:
            raise TimeoutError("XHand 动作超时，未确认到位")
        if now >= expires_ns:
            raise FeedbackUnavailable("等待 XHand 新鲜反馈超时")
        if frame["overcurrent"]:
            raise RobotError("XHand 反馈报告过流，停止动作")
        stamp = int(frame["timestamp_ns"])
        if stamp > max(after_ns, hand.feedback_after_ns) and sample_is_fresh(stamp, age, now):
            return stamp, frame["qpos"]
        time.sleep(min(0.01, (expires_ns - now) / 1e9))


def move_hand(hand: XHandProcess, actions, check_abort, writes: list[HandWrite]) -> None:
    tolerance = np.deg2rad(hand.cfg.home_tolerance_deg)
    for name, target in actions:
        print(f"→ {name} (deg)", np.rad2deg(target).round(2).tolist(), flush=True)
        deadline = time.monotonic_ns() + ACTION_TIMEOUT_NS
        stamp, _ = next_feedback(hand, check_abort, deadline_ns=deadline)
        code = hand.submit(
            target,
            mode="direct",
            feedback_timestamp_ns=stamp,
            deadline_ns=min(deadline, stamp + int(hand.cfg.feedback_max_age_s * 1e9)),
            check_abort=check_abort,
            writes=writes,
        )
        if code != 0:
            raise RobotError(f"XHand {name} 写入告警，SDK 返回 {code}")

        # 回执仅确认提交。用回执之后的不同实测帧确认到位，停留期间继续检查反馈。
        previous = time.monotonic_ns()
        consecutive = 0
        while consecutive < HAND_STABLE_SAMPLES:
            stamp, measured = next_feedback(hand, check_abort, after_ns=previous, deadline_ns=deadline)
            if previous <= hand.feedback_after_ns:
                consecutive = 0  # 读 CRC 前后的帧不连续。
            previous = stamp
            error = np.max(np.abs(measured - target))
            consecutive = consecutive + 1 if error <= tolerance else 0
        print(f"  {name} 已到位，最大误差 {np.rad2deg(error):.2f}°", flush=True)
        until = time.monotonic_ns() + DWELL_NS
        while stamp < until:
            stamp, measured = next_feedback(hand, check_abort, after_ns=stamp)
            if np.max(np.abs(measured - target)) > tolerance:
                raise RobotError(f"XHand {name} 停留期间偏离目标，停止动作")


def run_check(config: HandConfig, actions, finger_id: int | None, cancel_requested) -> None:
    with ExitStack() as cleanup:
        hand = XHandProcess(config)
        cleanup.callback(hand.disconnect)
        writes: list[HandWrite] = []
        try:
            initial = hand.connect(cancel_requested=cancel_requested)[0]
            print_feedback(initial, finger_id)
            if actions:
                if initial["overcurrent"]:
                    raise RobotError("XHand 初始反馈报告过流，取消动作")
                move_hand(hand, actions, cancel_check(cancel_requested), writes)
        except OperationCancelled:
            if not cancel_requested():
                raise
        finally:
            # 只读、连接失败和首次写入前取消时均不发送保持命令。
            if writes:
                result = hand.hold(mode="hold")
                if result.status != "acknowledged":
                    raise RobotError(f"XHand 停机保持异常，状态为 {result.status}")
                print("手部实测位置保持已获 SDK 确认")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="可信 Python 实验配置，仅使用 CONFIG.hand")
    parser.add_argument("--print-config", action="store_true", help="只打印手部配置，不连接设备")
    parser.add_argument("--finger-id", type=int, choices=TACTILE_JOINT_IDS, help="显示指定 SDK 指尖的触觉详情")
    parser.add_argument("--move", action="store_true", help="驱动真机执行手势序列，每次到位后停留 1 秒，Ctrl+C 中断")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config).hand
        if args.print_config:
            print(config)
            return 0
        if not config.enabled:
            raise ValueError("请先启用 CONFIG.hand.enabled")
        config.validate()
        actions = action_sequence(config) if args.move else []
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    configure_logging()
    return run_session_cli(lambda cancel: run_check(config, actions, args.finger_id, cancel), defer_sigint=True)


if __name__ == "__main__":
    raise SystemExit(main())
