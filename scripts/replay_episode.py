"""按标称频率回放绝对关节目标。结束后按 H 回位，S/Q 退出，Esc 急停。"""

from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(
        __doc__,
        check_help="离线核对来源、目标限位和步长，提示末端越界，不连接设备。",
        execute_help="执行所选轨迹，默认只做离线检查",
    )
    parser.add_argument("episode", nargs="?", help="包含 data.h5 的 Raw 目录")
    parser.add_argument("--segment", type=int, help="从 0 开始的连续段编号。也可以用 --rows 选取段内连续区间。")
    parser.add_argument("--rows", type=int, nargs=2, metavar=("START", "STOP"), help="原始行区间，左闭右开")
    runtime, args = cli.parse_experiment(parser, argv)
    if not args.print_config and args.episode is None:
        parser.error("除 --print-config 外需要指定 Raw 目录")

    try:
        if args.print_config:
            selection = {"episode": args.episode, "segment": args.segment, "rows": args.rows}
            cli.print_config(runtime, selection, ("replay", "arm", "hand", "environment.workspace"))
            return 0

        from dexmani_real.experiments.replay import ReplaySession, load_replay_trajectory
        from dexmani_real.utils.log import configure_logging

        configure_logging()
        if not args.execute:
            load_replay_trajectory(args.episode, runtime, segment=args.segment, rows=args.rows, review=True)
            return 0
        replay = ReplaySession(runtime, args.episode, segment=args.segment, rows=args.rows)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    return cli.run_session_cli(replay.run)


if __name__ == "__main__":
    raise SystemExit(main())
