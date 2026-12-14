"""顺序回放绝对关节 demo，结束后按 H 回初始位并退出。S/Q 停止退出，Esc 急停。"""

from __future__ import annotations

import argparse
import logging

from dexmani_real.config.real import load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", help="Raw episode 目录，data.h5 记录已提交的绝对关节目标")
    parser.add_argument("--config", help="导出 CONFIG 的可信 Python 配置")
    parser.add_argument(
        "--segment", type=int,
        help=(
            "连续区间编号，从 0 开始。多区间 Raw 必须指定。"
            "所选段每行都须有完整、有限的臂手关节目标。"
            "按标称频率回放。"
        ),
    )
    parser.add_argument("--timing-output", help="将回放提交和 xArm 实测时序写入新的 JSON 文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from dexmani_real.replay.run import run_replay
    from dexmani_real.runtime.lifecycle import run_session_cli
    from dexmani_real.utils.log import configure_logging

    configure_logging()
    try:
        runtime = load_config(args.config)
        return run_session_cli(lambda terminated: run_replay(
            args.episode, runtime, segment=args.segment, timing_output=args.timing_output,
            termination_requested=terminated,
        ))
    except (Exception, KeyboardInterrupt):
        logging.getLogger(__name__).exception("Replay failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
