"""检查 XHand 关节与触觉反馈。仅 --move 会驱动手部执行 HOME → fist → palm → V → OK → HOME。"""

from dexmani_real.kinematics.robot_model import XHAND_DISTAL_JOINT_IDS
from dexmani_real.robots.xhand.check import XHandCheck
from dexmani_real.ui import cli
from dexmani_real.utils.log import configure_logging


def main(argv=None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--finger-id", type=int, choices=XHAND_DISTAL_JOINT_IDS, help="显示指定 SDK 指尖的触觉详情")
    parser.add_argument(
        "--move", action="store_true", help="驱动真机执行手势序列，到位后按 hand_check.dwell_s 停留，Ctrl+C 中断"
    )
    runtime, args = cli.parse_experiment(parser, argv)
    try:
        if args.print_config:
            cli.print_config(runtime, vars(args), ("hand", "hand_check"))
            return 0
        check = XHandCheck(runtime.hand, runtime.hand_check, move=args.move, finger_id=args.finger_id)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    configure_logging()
    return cli.run_session_cli(check.run, defer_sigint=True)


if __name__ == "__main__":
    raise SystemExit(main())
