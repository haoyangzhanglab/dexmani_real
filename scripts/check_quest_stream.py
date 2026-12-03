"""Preflight the Quest/HTS right-hand stream without connecting to a robot."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import TIMEOUT_MAX

from dexmani_real.config.real import load_config
from dexmani_real.sensor.vr import (
    VRReceiveStatus,
    VRSample,
    _landmarks_to_flu,
    _pose_to_flu,
    iter_vr_events,
)
from dexmani_real.sensor.vr_diagnostics import (
    VRStreamDiagnostics,
    validate_wrist_quaternion,
)
from dexmani_real.utils.io import publish


class _CaptureExpired(Exception):
    pass


def _capture_events(config, status, duration):
    """Bound even a partial TCP line or a stream of empty UDP datagrams on Linux."""

    def expire(signum, frame):
        raise _CaptureExpired

    deadline = time.monotonic() + duration
    previous_handler = signal.signal(signal.SIGALRM, expire)
    try:
        with closing(
            iter_vr_events(
                config,
                source="hand",
                running=lambda: time.monotonic() < deadline,
                status=status,
            )
        ) as events:
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    signal.setitimer(signal.ITIMER_REAL, remaining)
                    event = next(events)
                except StopIteration:
                    break
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if time.monotonic() < deadline:
                    yield event
    except _CaptureExpired:
        return
    finally:
        signal.signal(signal.SIGALRM, previous_handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Quest 3S / Hand Tracking Streamer telemetry preflight"
    )
    parser.add_argument("--config", type=Path, help="Trusted Python experiment config")
    parser.add_argument("--port", type=int, help="Override CONFIG.vr.port")
    parser.add_argument(
        "--duration", type=float, default=30.0, help="Capture duration in seconds"
    )
    parser.add_argument(
        "--max-age-ms",
        type=float,
        default=500.0,
        help="Stale-frame diagnostic threshold",
    )
    parser.add_argument("--output", type=Path, help="Write a new JSON summary file")
    args = parser.parse_args(argv)

    if not 0 < args.duration <= TIMEOUT_MAX:
        parser.error("--duration must be positive and within the host timer range")
    max_age_s = args.max_age_ms / 1000.0
    if not math.isfinite(max_age_s) or max_age_s <= 0:
        parser.error("--max-age-ms must be finite and positive")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")

    output = args.output.expanduser() if args.output is not None else None
    if output is not None and os.path.lexists(output):
        parser.error(f"refusing to overwrite existing file: {output}")
    try:
        config = load_config(args.config).vr
        if args.port is not None:
            config = replace(config, port=args.port)
        config.validate()
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    try:
        from hand_tracking_sdk import TransportDisconnectedError
    except ImportError as exc:
        print(
            f"ERROR: hand_tracking_sdk is unavailable ({exc}). See docs/quest_3s.md for the required SDK.",
            file=sys.stderr,
        )
        return 2

    status = VRReceiveStatus()
    diagnostics = VRStreamDiagnostics(max_age_s=max_age_s)
    print(
        f"Quest/HTS {config.transport} {config.host}:{config.port} — start streaming the right hand.",
        file=sys.stderr,
    )
    interrupted = False
    receiver_error = None

    try:
        with closing(_capture_events(config, status, args.duration)) as events:
            for event in events:
                if isinstance(event, TransportDisconnectedError):
                    diagnostics.disconnects += 1
                    diagnostics.reset_stream(disconnected_ns=time.monotonic_ns())
                    print(f"VR transport disconnected: {event}", file=sys.stderr)
                    continue
                if event is None:
                    continue
                if not isinstance(event, VRSample) or event.landmarks is None:
                    diagnostics.reject("HTS did not produce a paired right-hand frame")
                    continue
                try:
                    # The shared converter normalizes its input. Inspect the wire norm first.
                    pose = event.pose
                    validate_wrist_quaternion((pose.qw, pose.qx, pose.qy, pose.qz))
                    wrist_pos, wrist_quat = _pose_to_flu(event.pose)
                    landmarks = _landmarks_to_flu(event.landmarks.points)
                except (ValueError, TypeError, OverflowError, AttributeError) as exc:
                    diagnostics.reject(str(exc))
                    continue
                diagnostics.observe(
                    wrist_pos=wrist_pos,
                    wrist_quat_wxyz=wrist_quat,
                    landmarks=landmarks,
                    wrist_recv_ts_ns=event.pose_recv_ts_ns,
                    landmarks_recv_ts_ns=event.landmarks_recv_ts_ns,
                    wrist_sequence_id=event.wrist_sequence_id,
                    landmarks_sequence_id=event.landmarks_sequence_id,
                    now_ns=time.monotonic_ns(),
                )
    except KeyboardInterrupt:
        interrupted = True
        print("Capture interrupted; summarizing received frames.", file=sys.stderr)
    except (ImportError, AttributeError, OSError) as exc:
        receiver_error = str(exc)
        print(
            f"ERROR: HTS receiver failed: {exc}. Check the endpoint and SDK in docs/quest_3s.md.",
            file=sys.stderr,
        )

    summary = {
        "device_label": "Meta Quest 3S (operator-declared; not hardware-detected)",
        "transport": config.transport,
        "host": config.host,
        "port": config.port,
        "duration_requested_s": args.duration,
        "max_age_ms": args.max_age_ms,
        "interrupted": interrupted,
        "receiver": {
            "lines_received": status.lines_received,
            "parse_errors": status.parse_errors,
            "transport_message": status.transport_message,
            "error": receiver_error,
        },
        "diagnostics": diagnostics.summary(),
        "clock_semantics": "host monotonic receive times; Quest optical sample time is unavailable",
    }
    rendered = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    print(rendered)
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent) as directory:
                temporary = Path(directory) / "summary.json"
                temporary.write_text(rendered + "\n", encoding="utf-8")
                publish(temporary, output)
        except FileExistsError:
            parser.error(f"refusing to overwrite existing file: {output}")
        except OSError as exc:
            parser.error(f"could not write summary: {exc}")
    if receiver_error is not None:
        return 2
    return 0 if diagnostics.frames > diagnostics.stale_frames else 1


if __name__ == "__main__":
    raise SystemExit(main())
