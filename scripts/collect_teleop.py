"""通过 VR 控制 xArm7 与 XHand，默认录制 Raw 示教。"""

import argparse
from pathlib import Path
from pprint import pprint

from dexmani_real.config.calibration_data import VR_TRANSFORM_PATH
from dexmani_real.config.real import load_config
from dexmani_real.config.teleop import DEFAULT_TASK_NAME


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task_name",
        metavar="TASK",
        nargs="?",
        default=DEFAULT_TASK_NAME,
        help="任务名，也是录制目录名（默认 %(default)s）",
    )
    parser.add_argument(
        "--record", action=argparse.BooleanOptionalAction, default=True, help="--no-record 关闭录制和相机"
    )
    parser.add_argument("--episodes-dir", default="episodes", help="录制根目录（默认 %(default)s）")
    parser.add_argument(
        "--max-duration", dest="max_duration_s", type=float, default=60.0, help="单段最长录制秒数（默认 %(default)g）"
    )
    parser.add_argument("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--print-config", action="store_true", help="只打印配置，不加载标定或硬件")
    parser.add_argument(
        "--vr-transform", dest="vr_transform_path", type=Path, default=VR_TRANSFORM_PATH, help="VR 朝向标定 JSON"
    )
    parser.add_argument(
        "--camera-calibration",
        dest="camera_calibration_path",
        type=Path,
        help="按序列号存放的外参 JSON，指定后必须包含当前相机",
    )
    parser.add_argument("--timing-output", type=Path, metavar="PATH", help="退出后保存时序诊断 JSON")
    options = vars(parser.parse_args(argv))
    try:
        runtime = load_config(options.pop("config"))
        if options.pop("print_config"):
            pprint({"runtime": runtime, "collection": {"enabled": options.pop("record"), **options}}, sort_dicts=False)
            return 0

        from dexmani_real.teleop.session import TeleopSession

        session = TeleopSession(runtime, **options)
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    from dexmani_real.runtime.lifecycle import run_session_cli

    return run_session_cli(session.run)


if __name__ == "__main__":
    raise SystemExit(main())
