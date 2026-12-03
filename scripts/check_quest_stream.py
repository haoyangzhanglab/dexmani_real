"""Preflight the Quest/HTS right-hand stream without connecting to a robot."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import TIMEOUT_MAX

from dexmani_real.config.real import load_config
from dexmani_real.config.sensor import VRConfig
from dexmani_real.sensor.vr import VRReceiveStatus, iter_vr_events
from dexmani_real.sensor.vr_diagnostics import VRStreamDiagnostics
from dexmani_real.utils.io import publish


class _CaptureExpired(Exception):
    pass


def _capture(
    config: VRConfig,
    status: VRReceiveStatus,
    diagnostics: VRStreamDiagnostics,
    duration: float,
) -> str | None:
    """Limit socket reads to the capture window, even when only a partial line arrives."""
    from hand_tracking_sdk import TransportDisconnectedError, TransportError

    def expire(signum, frame):
        raise _CaptureExpired

    deadline = time.monotonic() + duration
    previous_handler = signal.signal(signal.SIGALRM, expire)
    try:
        with closing(
            iter_vr_events(config, source="hand", running=lambda: True, status=status)
        ) as events:
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    signal.setitimer(signal.ITIMER_REAL, remaining)
                    event = next(events)
                except StopIteration:
                    break
                except (TransportError, OSError, AttributeError) as exc:
                    return str(exc)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if time.monotonic() >= deadline:
                    break
                if isinstance(event, TransportDisconnectedError):
                    diagnostics.record_disconnect(time.monotonic_ns())
                    print(f"VR transport disconnected: {event}", file=sys.stderr)
                elif event is not None:
                    diagnostics.observe(event, now_ns=time.monotonic_ns())
    except _CaptureExpired:
        pass
    finally:
        signal.signal(signal.SIGALRM, previous_handler)
    return None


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
    output = args.output.expanduser() if args.output is not None else None
    if output is not None and os.path.lexists(output):
        parser.error(f"refusing to overwrite existing file: {output}")
    try:
        config = load_config(args.config).vr
        if args.port is not None:
            config = replace(config, port=args.port)
        config.validate()
        diagnostics = VRStreamDiagnostics(max_age_s=args.max_age_ms / 1000)
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    status = VRReceiveStatus()
    print(
        f"Quest/HTS {config.transport} {config.host}:{config.port} — start streaming the right hand.",
        file=sys.stderr,
    )
    interrupted = False
    receiver_error = None

    try:
        receiver_error = _capture(config, status, diagnostics, args.duration)
    except KeyboardInterrupt:
        interrupted = True
        print("Capture interrupted; summarizing received frames.", file=sys.stderr)
    except ImportError as exc:
        receiver_error = f"hand_tracking_sdk is unavailable or incomplete: {exc}"
    except OSError as exc:
        receiver_error = str(exc)
    if receiver_error is not None:
        print(
            f"ERROR: HTS receiver failed: {receiver_error}. Check the endpoint and SDK in docs/quest_3s.md.",
            file=sys.stderr,
        )

    summary = {
        "transport": config.transport,
        "host": config.host,
        "port": config.port,
        "duration_requested_s": args.duration,
        "max_age_ms": args.max_age_ms,
        "interrupted": interrupted,
        "receiver": {**asdict(status), "error": receiver_error},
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
