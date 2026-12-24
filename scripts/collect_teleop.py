"""通过 VR 控制 xArm7 与 XHand，默认录制 Raw 示教。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("collect_teleop", __doc__))
