#!/usr/bin/env python3
"""Run policy rollouts with VR intervention recording."""

import argparse
import os
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.deployment import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_NUM_EPISODES,
    POLICY_RUNTIME_SECTIONS,
)
from dexmani_real.config.real import load_config

if __package__:
    from .run_policy import duration_budget, nonnegative_int, positive_int
else:
    from run_policy import duration_budget, nonnegative_int, positive_int


def build_parser():
    parser = argparse.ArgumentParser(
        description="Record human interventions during policy deployment. V switches control."
    )
    parser.add_argument("policy", metavar="POLICY", nargs="?", help="Trusted policy checkpoint or directory")
    parser.add_argument("--config", type=Path, help="Trusted Python experiment configuration")
    parser.add_argument("--num-episodes", type=int, default=DEFAULT_NUM_EPISODES)
    parser.add_argument(
        "--max-duration", dest="max_duration_s", type=duration_budget, default=DEFAULT_MAX_DURATION_S
    )
    parser.add_argument("--output", type=Path, help="Session output root (default: ./rollouts)")
    parser.add_argument("--camera-calibration", type=Path)
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--vr-transform", type=Path, default=VR_TRANSFORM_PATH)
    parser.add_argument("--weights", choices=("ema", "raw"))
    parser.add_argument("--inference-steps", type=positive_int)
    parser.add_argument("--seed", type=nonnegative_int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--print-config", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.policy is None and not args.print_config:
        parser.error("POLICY is required unless --print-config is used")
    runtime = load_config(args.config)
    if args.print_config:
        sections = (*POLICY_RUNTIME_SECTIONS, "teleop", "vr", "hand_retargeting")
        pprint({name: getattr(runtime, name) for name in sections}, sort_dicts=False)
        return 0

    from dexmani_real.deployment.dagger import DaggerPolicySession

    return DaggerPolicySession(
        runtime,
        args.policy,
        weights=args.weights,
        inference_steps=args.inference_steps,
        device=args.device,
        seed=args.seed,
        num_episodes=args.num_episodes,
        max_duration_s=args.max_duration_s,
        output_root=args.output,
        camera_calibration_path=args.camera_calibration,
        task_dir=args.task_dir,
        vr_transform_path=args.vr_transform,
    ).run()


if __name__ == "__main__":
    from dexmani_real.runtime.lifecycle import BackgroundShutdownTimeout

    try:
        raise SystemExit(main())
    except BackgroundShutdownTimeout:
        os._exit(1)
