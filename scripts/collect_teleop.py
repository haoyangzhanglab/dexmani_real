"""通过 VR 控制 xArm7 与 XHand，默认录制 Raw 示教。"""

import argparse
from pathlib import Path

from dexmani_real.configs.real import load_config, print_config
from dexmani_real.configs.teleop import DEFAULT_TASK_NAME
from dexmani_real.paths import VR_TRANSFORM_PATH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("task_name", metavar="TASK", nargs="?", default=DEFAULT_TASK_NAME, help="任务及子目录名（默认 %(default)s）")
    add("--record", action=argparse.BooleanOptionalAction, default=True, help="--no-record 关闭录制和相机，仍控制真机")
    add("--record-rgbd", action=argparse.BooleanOptionalAction, default=True, help="--no-record-rgbd 仅录低维信号")
    add("--episodes-dir", default="episodes", help="录制根目录（默认 %(default)s）")
    add("--max-duration", dest="max_duration_s", type=float, default=60.0, help="录制单段秒数上限（默认 %(default)g）")
    add("--config", type=Path, help="导出 CONFIG 的可信 Python 实验配置")
    add("--print-config", action="store_true", help="只打印配置，不加载标定或硬件")
    add("--vr-transform", dest="vr_transform_path", type=Path, default=VR_TRANSFORM_PATH, help="VR 朝向标定 JSON")
    add("--camera-calibration", dest="camera_calibration_path", type=Path, help="外参 JSON，须含当前相机序列号")
    options = vars(parser.parse_args(argv))
    try:
        runtime = load_config(options.pop("config"))
        if options.pop("print_config"):
            sections = ("teleop", "vr", "arm", "hand", "motion", "environment", "hand_retargeting")
            print_config(
                runtime, options, sections + (("camera",) if options["record"] and options["record_rgbd"] else ())
            )
            return 0

        from dexmani_real.experiments.teleop_session import TeleopSession

        session = TeleopSession(runtime, **options)
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    from dexmani_real.runtime.lifecycle import run_session_cli

    return run_session_cli(session.run)


if __name__ == "__main__":
    raise SystemExit(main())
