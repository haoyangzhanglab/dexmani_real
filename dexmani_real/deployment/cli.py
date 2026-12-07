"""Command-line options shared by policy evaluation and DAgger recording."""

import argparse
import math
import os
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
    POLICY_RUNTIME_SECTIONS,
)


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def duration_budget(raw: str) -> float | None:
    if raw.lower() == "none":
        return None
    try:
        seconds = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a duration in seconds or 'none'") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive, or 'none'")
    return seconds


def _add_common_arguments(parser: argparse.ArgumentParser):
    experiment = parser.add_argument_group("Experiment")
    experiment.add_argument(
        "policy", metavar="POLICY", nargs="?",
        help="Trusted checkpoint or directory containing checkpoints/latest.pt. "
             "Loading can construct objects from the saved configuration and execute code.",
    )
    experiment.add_argument("--config", type=Path, help="Trusted Python file executed to load CONFIG (RealConfig).")
    experiment.add_argument(
        "--num-episodes", type=positive_int, default=DEFAULT_NUM_EPISODES, metavar="N",
        help="Exit after N episodes that reached the running state have ended (default %(default)s).",
    )
    experiment.add_argument(
        "--max-duration", dest="max_duration_s", type=duration_budget, default=DEFAULT_MAX_DURATION_S,
        metavar="SECONDS|none",
        help="Seconds from episode start (default %(default)g). Use none to disable the time limit.",
    )

    data = parser.add_argument_group("Data and calibration")
    data.add_argument(
        "--output", type=Path, metavar="DIR", help="Session output root (defaults to ./rollouts for Raw recording).",
    )
    data.add_argument(
        "--camera-calibration", type=Path, metavar="JSON", help="Camera extrinsics keyed by serial number.",
    )
    data.add_argument("--task-dir", type=Path, metavar="DIR", help="Task assets required by HOI policies.")

    inference = parser.add_argument_group("Policy inference")
    inference.add_argument("--weights", choices=("ema", "raw"), help="Override the checkpoint weight selection.")
    inference.add_argument(
        "--inference-steps", type=positive_int, metavar="N", help="Override the saved inference steps.",
    )
    inference.add_argument(
        "--seed", type=nonnegative_int, default=0, help="Seed restored on policy context reset (default %(default)s).",
    )
    inference.add_argument("--device", default="cuda:0", help="Inference device (default %(default)s).")

    diagnostics = parser.add_argument_group("Diagnostics")
    diagnostics.add_argument("--print-config", action="store_true", help="Print the declared configuration and exit.")
    diagnostics.add_argument("-h", "--help", action="help", help="Show this help and exit.")
    return data


def build_mode_parser(mode: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    data = _add_common_arguments(parser)
    if mode == "eval":
        parser.description = "Evaluate a policy. Results go to the terminal unless --output or --record-raw is set."
        data.add_argument("--record-raw", action="store_true", help="Start each Raw segment at a complete arm and hand submission.")
    elif mode == "dagger":
        parser.description = "Record expert interventions during policy deployment. Press V to switch control."
        data.add_argument(
            "--vr-transform", type=Path, default=VR_TRANSFORM_PATH, metavar="JSON",
            help="Override the default VR orientation calibration.",
        )
    else:
        raise ValueError(f"Unknown policy mode {mode!r}. Expected 'eval' or 'dagger'.")
    return parser


def _create_session(mode, args, runtime):
    session_kwargs = {
        "weights": args.weights,
        "inference_steps": args.inference_steps,
        "device": args.device,
        "seed": args.seed,
        "num_episodes": args.num_episodes,
        "max_duration_s": args.max_duration_s,
        "output_root": args.output,
        "camera_calibration_path": args.camera_calibration,
        "task_dir": args.task_dir,
    }
    if mode == "eval":
        from dexmani_real.deployment.session import PolicySession

        return PolicySession(runtime, args.policy, record_raw=args.record_raw, **session_kwargs)

    from dexmani_real.deployment.dagger import DaggerPolicySession

    return DaggerPolicySession(runtime, args.policy, vr_transform_path=args.vr_transform, **session_kwargs)


def run_mode(mode: str, argv: list[str] | None = None) -> int:
    parser = build_mode_parser(mode)
    args = parser.parse_args(argv)
    if args.policy is None and not args.print_config:
        parser.error("POLICY is required unless --print-config is used")

    from dexmani_real.config.real import load_config

    runtime = load_config(args.config)
    if args.print_config:
        sections = (
            (*POLICY_RUNTIME_SECTIONS, "teleop", "vr", "hand_retargeting")
            if mode == "dagger" else POLICY_RUNTIME_SECTIONS
        )
        pprint({name: getattr(runtime, name) for name in sections}, sort_dicts=False)
        return 0
    return _create_session(mode, args, runtime).run()


def entrypoint(mode: str):
    from dexmani_real.runtime.lifecycle import BackgroundShutdownTimeout

    try:
        raise SystemExit(run_mode(mode))
    except BackgroundShutdownTimeout:
        os._exit(1)
