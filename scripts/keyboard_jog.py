"""键盘点动。按 R 返回配置的 HOME 姿态，启用灵巧手时先手后臂。"""

import argparse
from dataclasses import replace
from pathlib import Path

from dexmani_real.config.real import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--no-hand", action="store_true", help="不连接灵巧手，按 R 只回机械臂 HOME")
    parser.add_argument("--timing-output", type=Path, metavar="PATH", help="将控制提交时间写入新的 JSON 文件")
    args = parser.parse_args(argv)

    runtime = load_config(args.config)
    if args.no_hand:
        runtime = replace(runtime, hand=replace(runtime.hand, enabled=False))

    from dexmani_real.experiments.jog import KeyboardJog
    from dexmani_real.experiments.lifecycle import run_session_cli

    return run_session_cli(KeyboardJog(runtime, timing_output=args.timing_output).run)


if __name__ == "__main__":
    raise SystemExit(main())
