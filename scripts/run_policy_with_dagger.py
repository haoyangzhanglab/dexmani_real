#!/usr/bin/env python3
"""Run policy rollouts with VR intervention recording."""

from dexmani_real.deployment.cli import build_mode_parser, entrypoint, run_mode


def build_parser():
    return build_mode_parser("dagger")


def main(argv=None):
    return run_mode("dagger", argv)


if __name__ == "__main__":
    entrypoint("dagger")
