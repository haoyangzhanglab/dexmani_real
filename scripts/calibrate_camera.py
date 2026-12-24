"""在同一窗口点动 xArm7、采集 RealSense 样本并标定相机外参。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("calibrate_camera", __doc__))
