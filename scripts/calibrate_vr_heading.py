"""采集实时 VR 数据标定朝向，显示统计并保存对齐角度。"""

from __future__ import annotations

import argparse
import logging
import math
import signal
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import TIMEOUT_MAX

import numpy as np

from dexmani_real.calibration.vr_heading import estimate_heading, save_vr_transform
from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.real import load_config
from dexmani_real.geometry.pose import WXYZ_TO_XYZW
from dexmani_real.sensor.vr import (
    VRReceiveStatus,
    VRSample,
    iter_vr_events,
    rotation_to_flu,
)
from dexmani_real.teleop.audio import play_wav
from dexmani_real.utils.log import configure_logging

PRINT_INTERVAL_S = 5.0
DEFAULT_DURATION_S = 10.0
TRACKING_DATA_TIMEOUT_S = 120.0
PREPARE_S = 6.0


class _ReadDeadline(Exception):
    """在 Linux 主线程中中止仍在等待半包的 SDK 读取。"""


def events_until(events, deadline_ns: int):
    """仅在阻塞读取期间使用进程闹钟。采样窗口正常结束时停止迭代。"""
    from hand_tracking_sdk import TransportDisconnectedError

    def expire(signum, frame):
        raise _ReadDeadline

    while (remaining_ns := deadline_ns - time.monotonic_ns()) > 0:
        previous = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining_ns / 1e9)
            event = next(events)
        except _ReadDeadline:
            return
        except StopIteration as exc:
            raise TransportDisconnectedError("VR receiver stopped during calibration") from exc
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        # 末次读取已观测到的断线仍要交给标定流程处理。
        if isinstance(event, TransportDisconnectedError) or time.monotonic_ns() < deadline_ns:
            yield event


def read_heading(sample: VRSample) -> np.ndarray | None:
    try:
        return rotation_to_flu(sample.pose)
    except ValueError as exc:
        logging.getLogger(__name__).warning("Invalid VR heading rejected: %s", exc)
        return None


def tracking_status(status: VRReceiveStatus, reference: str) -> str:
    if status.lines_received == 0:
        return status.transport_message or "No telemetry received."
    if status.parse_errors == status.lines_received:
        message = f"Received {status.lines_received} lines that could not be parsed as HTS telemetry."
    else:
        pose = "head pose" if reference == "head" else "right wrist pose"
        message = f"Still waiting for a valid {pose}."
    return f"{status.transport_message} {message}" if status.transport_message else message


def wait_for_vr_tracking(
    events,
    reference: str,
    timeout_s: float,
    status: VRReceiveStatus,
) -> bool:
    started_ns = time.monotonic_ns()
    last_print_ns = started_ns
    for event in events_until(events, started_ns + int(timeout_s * 1e9)):
        if isinstance(event, VRSample) and read_heading(event) is not None:
            print("  VR tracking active\n", flush=True)
            return True
        now_ns = time.monotonic_ns()
        if now_ns - last_print_ns >= PRINT_INTERVAL_S * 1e9:
            elapsed = (now_ns - started_ns) // 1_000_000_000
            print(f"    {tracking_status(status, reference)} ({elapsed}s elapsed)", flush=True)
            last_print_ns = now_ns
    return False


def collect_headings(events, duration_s: float) -> np.ndarray:
    """摆位和采集共用一条连接，按 SDK 的主机接收时刻截取采样窗口。"""
    from hand_tracking_sdk import TransportDisconnectedError
    from scipy.spatial.transform import Rotation

    start_ns = time.monotonic_ns() + int(PREPARE_S * 1e9)
    deadline_ns = start_ns + int(duration_s * 1e9)
    forwards = []
    last_count = None
    for event in events_until(events, deadline_ns):
        if isinstance(event, TransportDisconnectedError):
            raise event
        now_ns = time.monotonic_ns()
        count = max(0, math.ceil((start_ns - now_ns) / 1e9))
        if count <= 3 and count != last_count:
            print(f"  {count}..." if count else f"  Collecting {duration_s:g}s (hold still)...", flush=True)
            last_count = count
        if (
            isinstance(event, VRSample)
            and start_ns <= event.pose_recv_ts_ns < deadline_ns
            and event.pose_recv_ts_ns <= now_ns
        ):
            quaternion = read_heading(event)
            if quaternion is not None:
                forwards.append(Rotation.from_quat(quaternion[WXYZ_TO_XYZW]).apply([1, 0, 0]))
    return np.asarray(forwards, dtype=np.float64).reshape(-1, 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VR heading calibration")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help=f"collection duration (s), default: {DEFAULT_DURATION_S}",
    )
    parser.add_argument(
        "--port", type=int, default=None, help="Override CONFIG.vr.port"
    )
    parser.add_argument("--config", type=Path, help="Trusted Python experiment file exporting CONFIG: RealConfig")
    parser.add_argument("--print-config", action="store_true", help="Print declared VR config without connecting")
    parser.add_argument(
        "--ref",
        choices=["wrist", "head"],
        default="head",
        help="reference: head=face robot +X, wrist=extend arm pointing at robot +X",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help=f"VR alignment JSON destination (default: {VR_TRANSFORM_PATH})",
    )
    args = parser.parse_args(argv)

    try:
        vr_config = load_config(args.config).vr
        if args.port is not None:
            vr_config = replace(vr_config, port=args.port)
        vr_config.validate()
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.print_config:
        print(vr_config)
        return 0

    if not 0 < args.duration <= TIMEOUT_MAX - PREPARE_S:
        parser.error("--duration must be positive and within the host timer range")

    ref_label = (
        "head (face robot +X)" if args.ref == "head" else "wrist (extend arm, point at robot +X)"
    )

    print("=" * 55)
    print("VR Heading Calibration")
    print(f"  reference:  {ref_label}")
    print(f"  duration:   {args.duration}s")
    print(f"  transport:  {vr_config.transport} {vr_config.host}:{vr_config.port}")
    print("=" * 55)

    configure_logging()
    status = VRReceiveStatus()
    print(f"\n  Waiting for VR tracking (up to {TRACKING_DATA_TIMEOUT_S:g} s).", flush=True)
    if vr_config.transport == "tcp_server":
        print(
            f"  HTS TCP Wired uses ADB reverse on port {vr_config.port}. "
            f"For TCP Wireless, use the PC's reachable IP and port {vr_config.port}.",
            flush=True,
        )
    tracking = "enable Head Pose" if args.ref == "head" else "enable right-hand tracking"
    print(f"  Put on the Quest, {tracking} in Hand Tracking Streamer, and tap Start.", flush=True)
    try:
        from hand_tracking_sdk import TransportDisconnectedError, TransportError
    except ImportError as exc:
        print(f"ERROR: HTS SDK unavailable or incomplete. Install the SDK linked in README.md. {exc}", file=sys.stderr)
        return 2
    try:
        with closing(iter_vr_events(vr_config, source=args.ref, running=lambda: True, status=status)) as events:
            if not wait_for_vr_tracking(events, args.ref, TRACKING_DATA_TIMEOUT_S, status):
                print(f"ERROR: tracking wait timed out. {tracking_status(status, args.ref)}", file=sys.stderr)
                return 1
            print(f"  Prepare for {PREPARE_S:g} s, then hold still for {args.duration:g} s.", flush=True)
            print(f"  Reference: {ref_label}.", flush=True)
            forwards = collect_headings(events, args.duration)
    except TransportDisconnectedError as exc:
        print(f"ERROR: VR disconnected during calibration. {exc}", file=sys.stderr)
        return 1
    except (ImportError, OSError, TransportError) as exc:
        print(f"ERROR: HTS receiver failed. {exc}", file=sys.stderr)
        return 2

    try:
        calibration = estimate_heading(forwards)
        output_path = save_vr_transform(calibration, args.output or VR_TRANSFORM_PATH)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"VR heading: {calibration.theta_deg:.2f}°, {calibration.frames} inliers, "
        f"{len(forwards) - calibration.frames} rejected"
    )
    print(
        f"Heading spread: σ={calibration.std_deg:.2f}°, "
        f"max={calibration.max_deviation_deg:.2f}°"
    )

    print(f"\nSaved to: {output_path}", flush=True)
    play_wav("轴向已标定.wav")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nVR heading calibration interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
