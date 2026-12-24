"""检查 XHand 关节与触觉反馈。仅 --move 会驱动手部执行 HOME → fist → palm → V → OK → HOME。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("check_xhand", __doc__))
