"""键盘点动。按 R 返回配置的 HOME 姿态，启用灵巧手时先手后臂。"""

from dataclasses import replace

from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--no-hand", action="store_true", help="不连接灵巧手，按 R 只回机械臂 HOME")
    runtime, args = cli.parse_experiment(parser, argv)
    if args.no_hand:
        runtime = replace(runtime, hand=replace(runtime.hand, enabled=False))

    if args.print_config:
        cli.print_config(runtime, vars(args), ("jog", *cli.ROBOT_SECTIONS))
        return 0

    from dexmani_real.teleoperators.keyboard import KeyboardTeleoperator

    return cli.run_session_cli(KeyboardTeleoperator(runtime).run)


if __name__ == "__main__":
    raise SystemExit(main())
