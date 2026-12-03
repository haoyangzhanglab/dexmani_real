"""Preflight the Quest/HTS right-hand stream without connecting to a robot."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from dexmani_real.config.real import load_config
from dexmani_real.sensor.vr import (
    VRReceiveStatus,
    VRSample,
    _landmarks_to_flu,
    _pose_to_flu,
    iter_vr_events,
)
from dexmani_real.sensor.vr_diagnostics import VRStreamDiagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Quest 3S / Hand Tracking Streamer telemetry preflight"
    )
    parser.add_argument("--config", type=Path, help="Trusted Python experiment config")
    parser.add_argument("--port", type=int, help="Override CONFIG.vr.port")
    parser.add_argument("--duration", type=float, default=30.0, help="Capture duration in seconds")
    parser.add_argument("--max-age-ms", type=float, default=500.0, help="Stale-frame diagnostic threshold")
    parser.add_argument("--output", type=Path, help="Write a new JSON summary file")
    args = parser.parse_args(argv)

    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if not math.isfinite(args.max_age_ms) or args.max_age_ms <= 0:
        parser.error("--max-age-ms must be finite and positive")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")

    config = load_config(args.config).vr
    if args.port is not None:
        config = replace(config, port=args.port)
    config.validate()

    try:
        from hand_tracking_sdk import TransportDisconnectedError
    except ImportError:
        print(
            "ERROR: hand_tracking_sdk is unavailable. Install the HTS client SDK used by this project environment.",
            file=sys.stderr,
        )
        return 2

    status = VRReceiveStatus()
    diagnostics = VRStreamDiagnostics(max_age_s=args.max_age_ms / 1000.0)
    deadline = time.monotonic() + args.duration
    print(f"Quest/HTS preflight: {config.transport} {config.host}:{config.port}")
    if config.transport == "tcp_server":
        print(
            "Wired: configure the Quest streamer to connect through ADB reverse. "
            "Wireless: use the PC reachable IP and port.",
        )
    print("Enable right-hand tracking in Hand Tracking Streamer and start streaming.")
    print(f"Collecting for {args.duration:.1f} s; no robot is opened and no Raw data is written.")

    try:
        with closing(iter_vr_events(
            config, source="hand", running=lambda: time.monotonic() < deadline, status=status,
        )) as events:
            for event in events:
                if time.monotonic() >= deadline:
                    break
                if isinstance(event, TransportDisconnectedError):
                    diagnostics.disconnects += 1
                    diagnostics.reset_stream()
                    print(f"VR transport disconnected: {event}", file=sys.stderr)
                    continue
                if event is None:
                    continue
                if not isinstance(event, VRSample) or event.landmarks is None:
                    diagnostics.reject("HTS did not produce a paired right-hand frame")
                    continue
                try:
                    wrist_pos, wrist_quat = _pose_to_flu(event.pose)
                    landmarks = _landmarks_to_flu(event.landmarks.points)
                except (ValueError, TypeError) as exc:
                    diagnostics.reject(str(exc))
                    continue
                diagnostics.observe(
                    wrist_pos=wrist_pos,
                    wrist_quat_wxyz=wrist_quat,
                    landmarks=landmarks,
                    wrist_recv_ts_ns=int(event.pose_recv_ts_ns),
                    landmarks_recv_ts_ns=int(event.landmarks_recv_ts_ns),
                    wrist_sequence_id=int(event.wrist_sequence_id),
                    landmarks_sequence_id=int(event.landmarks_sequence_id),
                    now_ns=time.monotonic_ns(),
                )
    except KeyboardInterrupt:
        print("Capture interrupted; summarizing received frames.")
    except ImportError as exc:
        print(f"ERROR: HTS client initialization failed: {exc}", file=sys.stderr)
        return 2

    summary = {
        "device_label": "Meta Quest 3S (operator-declared; not hardware-detected)",
        "transport": config.transport,
        "host": config.host,
        "port": config.port,
        "duration_requested_s": args.duration,
        "receiver": {
            "lines_received": status.lines_received,
            "parse_errors": status.parse_errors,
            "transport_message": status.transport_message,
        },
        "diagnostics": diagnostics.summary(),
        "clock_semantics": "host monotonic receive times; Quest optical sample time is unavailable",
    }
    rendered = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    print(rendered)
    if args.output is not None:
        output = args.output.expanduser()
        if output.exists():
            parser.error(f"refusing to overwrite existing file: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Summary written to {output}")
    return 0 if diagnostics.frames > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
