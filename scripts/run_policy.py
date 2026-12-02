"""真机策略评估入口。"""

from dexmani_real.deployment.cli import build_mode_parser, entrypoint, run_mode


def build_parser():
    return build_mode_parser("eval")


def main(argv=None):
    return run_mode("eval", argv)


if __name__ == "__main__":
    entrypoint("eval")
