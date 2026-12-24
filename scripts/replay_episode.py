"""按标称频率回放绝对关节目标。结束后按 H 回位，S/Q 退出，Esc 急停。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("replay_episode", __doc__))
