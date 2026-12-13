"""
    通过 VR 控制 xArm7/XHand，并将示教录制为 Raw episode。
    python scripts/collect_teleop.py pnp_apple_banana
"""

from __future__ import annotations

import argparse
import os
import signal
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.real import load_config
from dexmani_real.config.teleop import DEFAULT_TASK_NAME


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VR Teleop xArm7 + XHand with recording")
    parser.add_argument(
        "task_name",
        metavar="TASK",
        nargs="?",
        default=DEFAULT_TASK_NAME,
        help=(
            "Task label and recording subdirectory <episodes-dir>/<task_name>/ (unused with --no-record); "
            f"default: {DEFAULT_TASK_NAME!r}."
        ),
    )
    parser.add_argument(
        "--record", action=argparse.BooleanOptionalAction, default=True,
        help="Enable/disable capture and camera",
    )
    parser.add_argument(
        "--episodes-dir", default="episodes",
        help="Capture root directory, relative to cwd; supports ~ (default: %(default)s)",
    )
    parser.add_argument(
        "--max-duration", dest="max_duration_s", type=float, default=60.0,
        help="Maximum duration of each capture in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--config", type=Path, help="Trusted Python experiment file exporting CONFIG: RealConfig"
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print Real config and recording options without loading hardware or calibration",
    )
    parser.add_argument("--vr-transform", dest="vr_transform_path", type=Path, default=VR_TRANSFORM_PATH,
                        help="Explicit VR alignment JSON")
    parser.add_argument(
        "--camera-calibration", dest="camera_calibration_path", type=Path,
        help="Extrinsics JSON keyed by camera serial for Raw recording. A supplied file must contain the active camera.",
    )
    parser.add_argument("--timing-output", type=Path, metavar="PATH", help="退出后保存遥操作时序诊断 JSON")
    options = vars(parser.parse_args(argv))
    runtime = load_config(options.pop("config"))
    if options.pop("print_config"):
        pprint({"runtime": runtime, "collection": {"enabled": options.pop("record"), **options}}, sort_dicts=False)
        return 0

    from dexmani_real.teleop.run import run_teleop

    terminated = False

    def request_termination(_signum, _frame):
        nonlocal terminated
        terminated = True

    previous = signal.signal(signal.SIGTERM, request_termination)
    try:
        result = run_teleop(runtime, termination_requested=lambda: terminated, **options)
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 128 + signal.SIGTERM if terminated and result == 0 else result


if __name__ == "__main__":
    from dexmani_real.runtime.lifecycle import BackgroundShutdownTimeout

    try:
        raise SystemExit(main())
    except BackgroundShutdownTimeout:
        os._exit(1)
