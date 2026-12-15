"""按标称频率回放绝对关节目标。结束后按 H 回位，S/Q 退出，Esc 急停。"""

import argparse

from dexmani_real.config.real import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", help="包含 data.h5 的 Raw 目录")
    parser.add_argument("--config", help="导出 CONFIG 的可信 Python 配置")
    parser.add_argument("--segment", type=int, help="从 0 开始的连续段编号。多段时必填，段内每行都须有完整的臂手目标。")
    parser.add_argument("--timing-output", help="将回放行号和控制提交时间写入新的 JSON 文件")
    args = parser.parse_args(argv)

    from dexmani_real.experiments.lifecycle import run_session_cli
    from dexmani_real.experiments.replay import Replay
    from dexmani_real.utils.log import configure_logging

    configure_logging()
    try:
        replay = Replay(load_config(args.config), args.episode, segment=args.segment, timing_output=args.timing_output)
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    return run_session_cli(replay.run)


if __name__ == "__main__":
    raise SystemExit(main())
