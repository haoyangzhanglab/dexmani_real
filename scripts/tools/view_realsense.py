"""预览 RealSense RGB-D，按 P 开关点云、S 切换 raw/processed。"""

from contextlib import closing

from dexmani_real.cameras.realsense import RealSenseCamera
from dexmani_real.ui import cli
from dexmani_real.ui.image import ImageViewer
from dexmani_real.ui.realsense import RealSenseViewer
from dexmani_real.utils.log import configure_logging


def main(argv=None) -> int:
    parser = cli.experiment_parser(__doc__)
    parser.add_argument("--camera-calibration")
    parser.add_argument("--cloud", choices=("raw", "processed"), help="启动时打开点云并指定初始类型；P 开关，S 切换")
    runtime, args = cli.parse_experiment(parser, argv)
    if args.print_config:
        cli.print_config(runtime, vars(args), ("camera", "pointcloud", "environment"))
        return 0
    runtime.camera.validate()
    configure_logging()
    # 预览沿用相机的曝光优先级。
    camera = RealSenseCamera(runtime.camera, prioritize_fps=False)
    with camera.stream(), closing(ImageViewer("RealSense RGB-D | P=cloud S=raw/processed Q/Esc=quit")) as viewer:
        print(f"Connected: {camera.active_serial}")
        RealSenseViewer(camera, runtime, calibration_path=args.camera_calibration, cloud=args.cloud).capture(viewer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
