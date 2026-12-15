"""采集实时 VR 数据标定朝向，显示统计并保存对齐角度。"""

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
from dexmani_real.sensors.vr import VRSample, iter_vr_events, rotation_to_flu
from dexmani_real.teleop.audio import play_wav
from dexmani_real.utils.log import configure_logging

DEFAULT_DURATION_S = 10.0
TRACKING_DATA_TIMEOUT_S = 120.0
PREPARE_S = 6.0


class _ReadDeadline(Exception):
    """在 Linux 主线程中中止仍在等待半包的 SDK 读取。"""


def events_until(events, deadline_ns: int):
    """仅在阻塞读取期间使用进程闹钟。采样窗口正常结束时停止迭代。"""
    from hand_tracking_sdk import TransportDisconnectedError

    def expire(_signum, _frame):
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
        if not isinstance(event, VRSample) or not start_ns <= event.pose_recv_ts_ns < deadline_ns:
            continue
        if event.pose_recv_ts_ns <= now_ns and (quaternion := read_heading(event)) is not None:
            forwards.append(Rotation.from_quat(quaternion[WXYZ_TO_XYZW]).apply([1, 0, 0]))
    return np.asarray(forwards, dtype=np.float64).reshape(-1, 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="标定 VR 前向与机器人基座 +X 轴之间的水平夹角")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S, help="采样秒数（默认 %(default)g）")
    parser.add_argument("--port", type=int, help="覆盖 CONFIG.vr.port")
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--print-config", action="store_true", help="只打印 VR 配置，不连接设备")
    parser.add_argument(
        "--ref", choices=("wrist", "head"), default="head", help="head 面朝机器人 +X，wrist 伸直右臂指向机器人 +X"
    )
    parser.add_argument("--output", type=Path, default=VR_TRANSFORM_PATH, help="标定 JSON 路径（默认 %(default)s）")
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

    configure_logging()
    target = "Head Pose，面朝" if args.ref == "head" else "右手跟踪，伸直右臂指向"
    print(f"HTS {vr_config.transport} {vr_config.host}:{vr_config.port}，等待追踪上限 {TRACKING_DATA_TIMEOUT_S:g} 秒。")
    if vr_config.transport == "tcp_server":
        print(f"有线 TCP 用 ADB reverse 映射端口 {vr_config.port}，无线请填电脑 IP 和该端口。")
    print(f"戴好头显，在 Hand Tracking Streamer 启用{target}机器人 +X 方向，按 Start。", flush=True)
    try:
        from hand_tracking_sdk import TransportDisconnectedError, TransportError
    except ImportError as exc:
        print(f"ERROR: HTS SDK unavailable or incomplete. Install the SDK linked in README.md. {exc}", file=sys.stderr)
        return 2
    try:
        with closing(iter_vr_events(vr_config, source=args.ref, running=lambda: True)) as events:
            deadline_ns = time.monotonic_ns() + int(TRACKING_DATA_TIMEOUT_S * 1e9)
            for event in events_until(events, deadline_ns):
                if isinstance(event, VRSample) and read_heading(event) is not None:
                    break
            else:
                print(f"等待有效的 {args.ref} 位姿超时，请检查 HTS 连接和追踪模式。", file=sys.stderr)
                return 1
            print(f"已收到有效位姿。准备 {PREPARE_S:g} 秒，随后保持静止 {args.duration:g} 秒。", flush=True)
            forwards = collect_headings(events, args.duration)
    except TransportDisconnectedError as exc:
        print(f"ERROR: VR disconnected during calibration. {exc}", file=sys.stderr)
        return 1
    except (ImportError, OSError, TransportError) as exc:
        print(f"ERROR: HTS receiver failed. {exc}", file=sys.stderr)
        return 2

    try:
        calibration = estimate_heading(forwards)
        output_path = save_vr_transform(calibration, args.output)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    rejected = len(forwards) - calibration.frames
    print(f"VR heading {calibration.theta_deg:.2f}°, {calibration.frames} inliers, {rejected} rejected")
    print(f"σ={calibration.std_deg:.2f}°, max={calibration.max_deviation_deg:.2f}° | {output_path}", flush=True)
    play_wav("轴向已标定.wav")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nVR heading calibration interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
