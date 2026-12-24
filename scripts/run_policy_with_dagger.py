#!/usr/bin/env python3
"""Run policy rollouts with VR intervention recording."""

from dexmani_real.experiments.rollout.cli import main

if __name__ == "__main__":
    raise SystemExit(main(dagger=True))
