"""预览 RealSense RGB-D，按 P 开关点云、S 切换 raw/processed。"""

import argparse
from contextlib import closing

from dexmani_real.configs.real import load_config
from dexmani_real.devices.camera import RealSenseCamera
from dexmani_real.ui.image import ImageViewer
from dexmani_real.ui.realsense import RealSenseViewer
from dexmani_real.utils.log import configure_logging


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="导出 CONFIG 的可信 Python 实验配置")
    parser.add_argument("--camera-calibration")
    parser.add_argument("--cloud", choices=("raw", "processed"), help="启动时打开点云并指定初始类型；P 开关，S 切换")
    args = parser.parse_args(argv)
    runtime = load_config(path=args.config)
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
