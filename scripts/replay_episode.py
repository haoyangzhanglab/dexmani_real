"""按标称频率回放绝对关节目标。结束后按 H 回位，S/Q 退出，Esc 急停。"""

import argparse

from dexmani_real.configs.real import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("episode", help="包含 data.h5 的 Raw 目录")
    parser.add_argument("--config", help="导出 CONFIG 的可信 Python 配置")
    parser.add_argument("--segment", type=int, help="从 0 开始的连续段编号。也可以用 --rows 选取段内连续区间。")
    parser.add_argument("--rows", type=int, nargs=2, metavar=("START", "STOP"), help="原始行区间，左闭右开")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="执行所选轨迹，默认只做离线检查")
    mode.add_argument("--check", action="store_true", help="离线核对来源、目标限位和步长，提示末端越界，不连接设备。")
    args = parser.parse_args(argv)

    from dexmani_real.experiments.replay import Replay, load_trajectory
    from dexmani_real.runtime.lifecycle import run_session_cli
    from dexmani_real.utils.log import configure_logging

    configure_logging()
    try:
        runtime = load_config(args.config)
        if not args.execute:
            load_trajectory(args.episode, runtime, segment=args.segment, rows=args.rows, review=True)
            return 0
        replay = Replay(runtime, args.episode, segment=args.segment, rows=args.rows)
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    return run_session_cli(replay.run)


if __name__ == "__main__":
    raise SystemExit(main())
