"""连接 XHand，显示首次关节和触觉反馈，不发送动作。"""

import argparse
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import load_config
from dexmani_real.devices.hand.feedback import TACTILE_CHANNELS, TACTILE_JOINT_IDS
from dexmani_real.devices.hand.process import XHandProcess
from dexmani_real.runtime.lifecycle import run_session_cli
from dexmani_real.utils.log import configure_logging


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="可信 Python 实验配置，仅使用 CONFIG.hand")
    parser.add_argument("--print-config", action="store_true", help="只打印手部配置，不连接设备")
    args = parser.parse_args(argv)
    config = load_config(args.config).hand
    if args.print_config:
        print(config)
        return 0
    if not config.enabled:
        parser.error("请先启用 CONFIG.hand.enabled")
    config.validate()
    configure_logging()

    def check(cancel_requested):
        hand = XHandProcess(config)
        try:
            frame = hand.connect(cancel_requested=cancel_requested)[0]
            print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
            for channel in TACTILE_CHANNELS:
                stamps = frame[f"tactile_{channel}_timestamp_ns"]
                valid = [joint for joint, stamp in zip(TACTILE_JOINT_IDS, stamps, strict=True) if stamp]
                print(f"{channel} 有触觉反馈的关节", valid)
        finally:
            hand.disconnect()

    return run_session_cli(check)


if __name__ == "__main__":
    raise SystemExit(main())
