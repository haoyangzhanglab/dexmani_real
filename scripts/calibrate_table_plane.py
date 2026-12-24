"""用空桌面的多帧 RealSense 深度拟合基座系桌面平面，确认后保存。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("calibrate_table_plane", __doc__))
