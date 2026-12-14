"""Command-line options shared by policy evaluation and DAgger recording."""

import argparse
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
    resolve_budget,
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
    return None if raw.lower() == "none" else float(raw)


def build_parser(*, dagger: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    experiment = parser.add_argument_group("Experiment")
    experiment.add_argument(
        "policy", metavar="POLICY", nargs="?",
        help="Trusted checkpoint or directory containing checkpoints/latest.pt. "
             "Loading can construct objects from the saved configuration and execute code.",
    )
    experiment.add_argument("--config", type=Path, help="Trusted Python file executed to load CONFIG (RealConfig).")
    experiment.add_argument(
        "--num-episodes", type=int, default=DEFAULT_NUM_EPISODES, metavar="N",
        help="Count episodes from control admission, including discarded runs (default %(default)s).",
    )
    experiment.add_argument(
        "--max-duration", dest="max_duration_s", type=duration_budget, default=DEFAULT_MAX_DURATION_S,
        metavar="SECONDS|none",
        help="Seconds from control admission, including holds (default %(default)g). Use none for no limit.",
    )

    data = parser.add_argument_group("Data and calibration")
    data.add_argument(
        "--output", dest="output_root", type=Path, metavar="DIR",
        help="Session output root (defaults to ./rollouts for Raw recording).",
    )
    data.add_argument(
        "--camera-calibration", dest="camera_calibration_path", type=Path, metavar="JSON",
        help="Camera extrinsics keyed by serial number.",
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

    if not dagger:
        parser.description = "Evaluate a policy. Results go to the terminal unless --output or --record-raw is set."
        data.add_argument("--record-raw", action="store_true", help="Start each Raw segment at a complete arm and hand submission.")
    else:
        parser.description = "Record only expert interventions in Raw. Press V to request a handover."
        data.add_argument(
            "--vr-transform", dest="dagger_vr_transform", type=Path, default=VR_TRANSFORM_PATH, metavar="JSON",
            help="Override the default VR orientation calibration.",
        )
    return parser


def main(argv: list[str] | None = None, *, dagger: bool = False) -> int:
    parser = build_parser(dagger=dagger)
    options = vars(parser.parse_args(argv))
    print_config = options.pop("print_config")
    if options["policy"] is None and not print_config:
        parser.error("POLICY is required unless --print-config is used")

    from dexmani_real.config.real import load_config

    try:
        runtime = load_config(options.pop("config"))
        if print_config:
            resolve_budget(options["num_episodes"], options["max_duration_s"])
            sections: tuple[str, ...] = (
                "execution", "arm", "hand", "motion", "camera", "pointcloud", "hand_pointcloud",
                "hoi_tracking", "environment",
            )
            if dagger:
                sections += ("teleop", "vr", "hand_retargeting")
            pprint({name: getattr(runtime, name) for name in sections}, sort_dicts=False)
            return 0

        from dexmani_real.deployment.session import PolicySession

        session = PolicySession(runtime, **options)
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    from dexmani_real.runtime.lifecycle import run_session_cli

    return run_session_cli(session.run)
