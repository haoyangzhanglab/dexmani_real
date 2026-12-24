import time
from functools import partial

import numpy as np

from dexmani_real.configs.real import XHandConfig
from dexmani_real.kinematics.robot_model import XHAND_DISTAL_JOINT_IDS, validate_hand_target
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import FeedbackUnavailable, OperationCancelled, RobotError
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS, TACTILE_SCALE_DIVISOR
from dexmani_real.robots.xhand.process import XHandProcess, cancel_check
from dexmani_real.robots.xhand.protocol import HAND_STABLE_SAMPLES
from dexmani_real.ui.cli import ConfigParser, run_session_cli
from dexmani_real.utils import reject_if, require, sample_is_fresh

# SDK 关节顺序，单位为度。HOME 和张掌均使用工位配置的 home_qpos_deg。
GESTURES = {
    "fist": [11.85, 74.58, 40.0, -3.08, 106.02, 109.5, 109.75, 107.56, 107.66, 109.5, 109.1, 109.15],
    "V": [38.32, 90.0, 52.08, 6.21, 2.6, 5.0, 2.1, 5.0, 109.5, 109.5, 109.5, 109.23],
    "OK": [49.0, 43.0, 48.0, 0.0, 48.0, 48.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0],
}
ACTION_TIMEOUT_NS, DWELL_NS = 2_000_000_000, 1_000_000_000


def check_xhand(config: XHandConfig, cancel_requested, *, move: bool):
    require(config.enabled, "请先启用 hand.enabled")
    actions = action_sequence(config) if move else []
    hand = XHandProcess(config, motion=MotionAuthority())
    try:
        initial = hand.connect(cancel_requested=cancel_requested)[0]
        print_feedback(initial)
        if actions:
            move_hand(hand, actions, cancel_check(cancel_requested))
    except OperationCancelled as exc:
        # Ctrl+C 与断流或写入未确认可同时到达，不能把设备故障记成普通取消。
        if type(exc) is not OperationCancelled or not cancel_requested():
            raise
    finally:
        try:
            if hand.is_connected and hand.io.next_send_ns.value and not hand.io.safety.fault:
                hand.hold()
                print("手部实测位置保持已获 SDK 确认")
        finally:
            hand.disconnect()


def action_sequence(config: XHandConfig) -> list[tuple[str, np.ndarray]]:
    """在打开设备前校验整组手势，避免前半组已发送才发现后面的目标越界。"""
    home = config.home_qpos_rad
    targets = {"HOME": home, "palm": home}
    for name, degrees in GESTURES.items():
        try:
            targets[name] = validate_hand_target(np.deg2rad(degrees), config.qpos_min_rad, config.qpos_max_rad)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} 超出手部操作范围，{exc}") from exc
    return [(name, targets[name]) for name in ("HOME", "fist", "palm", "V", "OK", "HOME")]


def print_feedback(frame) -> None:
    print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
    for channel in TACTILE_CHANNELS:
        stamps = frame[f"tactile_{channel}_timestamp_ns"]
        values = frame[f"tactile_{channel}"]
        peaks = {
            joint: round(float(np.abs(data).max()), 3)
            for joint, stamp, data in zip(XHAND_DISTAL_JOINT_IDS, stamps, values, strict=True)
            if stamp and np.isfinite(data).all()
        }
        print(f"{channel} 各有效关节峰值 (SDK / {TACTILE_SCALE_DIVISOR:g})", peaks)


def next_feedback(hand, check_abort, *, after_ns=0, deadline_ns=None):
    expires_ns = (after_ns or time.monotonic_ns()) + hand.cfg.feedback_max_age_ns
    while True:
        check_abort()
        frame, now = hand.latest_feedback()[0], time.monotonic_ns()
        reject_if(deadline_ns is not None and now >= deadline_ns, "XHand 动作超时，未确认到位", TimeoutError)
        reject_if(now >= expires_ns, "等待 XHand 新鲜反馈超时", FeedbackUnavailable)
        hand.io.safety.require_ready()
        stamp = int(frame["timestamp_ns"])
        if stamp > after_ns and sample_is_fresh(stamp, hand.cfg.feedback_max_age_s, now):
            return stamp, frame["qpos"]
        time.sleep(min(0.01, (expires_ns - now) / 1e9))


def move_hand(hand, actions, check_abort):
    tolerance = np.deg2rad(hand.cfg.home_tolerance_deg)
    for name, target in actions:
        print(f"→ {name} (deg)", np.rad2deg(target).round(2).tolist(), flush=True)
        deadline = time.monotonic_ns() + ACTION_TIMEOUT_NS
        stamp, _ = next_feedback(hand, check_abort, deadline_ns=deadline)
        code = hand.submit(target, stamp, deadline, check_abort)
        reject_if(code != 0, f"XHand {name} 写入告警，SDK 返回 {code}", RobotError)

        stamp, consecutive = time.monotonic_ns(), 0
        while consecutive < HAND_STABLE_SAMPLES:
            stamp, measured = next_feedback(hand, check_abort, after_ns=stamp, deadline_ns=deadline)
            error = np.max(np.abs(measured - target))
            consecutive = consecutive + 1 if error <= tolerance else 0
        print(f"  {name} 已到位，最大误差 {np.rad2deg(error):.2f}°", flush=True)

        until = time.monotonic_ns() + DWELL_NS
        while stamp < until:
            stamp, measured = next_feedback(hand, check_abort, after_ns=stamp)
            reject_if(
                np.max(np.abs(measured - target)) > tolerance, f"XHand {name} 停留期间偏离目标，停止动作", RobotError
            )


if __name__ == "__main__":
    parser = ConfigParser("连接 XHand 检查反馈，--move 执行手势")
    parser.add_argument("--move", action="store_true", help="驱动真机执行手势序列")
    with parser.options() as (cfg, opts):
        run = partial(check_xhand, cfg.hand, **opts)
        raise SystemExit(run_session_cli(run, defer_sigint=True))
