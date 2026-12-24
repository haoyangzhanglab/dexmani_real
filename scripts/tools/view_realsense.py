"""预览 RealSense RGB-D，按 P 开关点云、S 切换 raw/processed。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("view_realsense", __doc__))
