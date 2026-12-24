"""在同一窗口点动 xArm7、采集 RealSense 样本并标定相机外参。"""

from pathlib import Path

from dexmani_real.paths import CAMERAS_PATH
from dexmani_real.ui import cli


def main(argv: list[str] | None = None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--output", type=Path, default=CAMERAS_PATH, help="按相机序列号更新外参 JSON，默认 %(default)s")
    runtime, args = cli.parse_experiment(parser, argv)
    if args.print_config:
        cli.print_config(
            runtime, vars(args), ("camera", "arm", "jog", "motion", "ik", "environment", "calibration.hand_eye")
        )
        return 0

    from dexmani_real.calibration.camera.session import CameraCalibrator

    calibrator = CameraCalibrator(runtime, output_path=args.output)
    return cli.run_session_cli(calibrator.run)


if __name__ == "__main__":
    raise SystemExit(main())
