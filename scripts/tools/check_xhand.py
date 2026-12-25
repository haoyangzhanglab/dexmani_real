from functools import partial
import numpy as np
from dexmani_real.configs.real import XHandConfig
from dexmani_real.kinematics.robot_model import XHAND_DISTAL_JOINT_IDS
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.commands import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS, TACTILE_SCALE_DIVISOR
from dexmani_real.robots.xhand.process import XHandProcess
from dexmani_real.ui.cli import ConfigParser, run_session_cli
from dexmani_real.utils import reject_if, require

def check_xhand(config: XHandConfig, cancel_requested):
    require(config.enabled, "请先启用 hand.enabled")

    def check():
        reject_if(cancel_requested(), "XHand check cancelled", OperationCancelled)

    hand = XHandProcess(config, motion=MotionAuthority())
    try:
        print_feedback(hand.connect(check_abort=check))
    except OperationCancelled as exc:
        if type(exc) is not OperationCancelled or not cancel_requested():
            raise
    finally:
        hand.disconnect()

def print_feedback(frame) -> None:
    print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
    for channel in TACTILE_CHANNELS:
        stamps, values = frame[f"tactile_{channel}_timestamp_ns"], frame[f"tactile_{channel}"]
        peaks = {
            joint: round(float(np.abs(data).max()), 3)
            for joint, stamp, data in zip(XHAND_DISTAL_JOINT_IDS, stamps, values, strict=True) if stamp and np.isfinite(data).all()
        }
        print(f"{channel} 各有效关节峰值 (SDK / {TACTILE_SCALE_DIVISOR:g})", peaks)

if __name__ == "__main__":
    with ConfigParser("读取 XHand 关节角与指尖触觉，不发送动作").options() as (cfg, _):
        raise SystemExit(run_session_cli(partial(check_xhand, cfg.hand)))
