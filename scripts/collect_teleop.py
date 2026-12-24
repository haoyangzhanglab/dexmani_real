"""通过 VR 控制 xArm7 与 XHand，默认录制 Raw 示教。"""

import argparse
from pathlib import Path

from dexmani_real.configs.deploy import DEFAULT_TASK_NAME
from dexmani_real.configs.real import load_session_config
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(__doc__)
    add = parser.add_argument
    add("task_name", metavar="TASK", nargs="?", default=DEFAULT_TASK_NAME, help="任务及子目录名（默认 %(default)s）")
    add("--record", action=argparse.BooleanOptionalAction, default=True, help="--no-record 关闭录制和相机，仍控制真机")
    add("--record-rgbd", action=argparse.BooleanOptionalAction, default=True, help="--no-record-rgbd 仅录低维信号")
    add("--episodes-dir", default="episodes", help="录制根目录（默认 %(default)s）")
    add(
        "--max-duration",
        dest="max_duration_s",
        type=float,
        default=argparse.SUPPRESS,
        help="单段秒数上限，覆盖 run.max_duration_s",
    )
    add("--vr-transform", dest="vr_transform_path", type=Path, default=VR_TRANSFORM_PATH, help="VR 朝向标定 JSON")
    add("--camera-calibration", dest="camera_calibration_path", type=Path, help="外参 JSON，须含当前相机序列号")
    options = vars(parser.parse_args(argv))
    try:
        runtime = load_session_config(options)
        if options.pop("print_config"):
            sections: tuple[str, ...] = cli.TELEOP_SECTIONS + cli.ROBOT_SECTIONS
            if options["record"]:
                sections += ("run.max_duration_s",)
                if options["record_rgbd"]:
                    sections += ("camera",)
            cli.print_config(runtime, options, sections)
            return 0

        from dexmani_real.experiments.record import RecordSession

        session = RecordSession(runtime, **options)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    return cli.run_session_cli(session.run)


if __name__ == "__main__":
    raise SystemExit(main())
