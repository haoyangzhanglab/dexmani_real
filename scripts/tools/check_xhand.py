from functools import partial
import numpy as np
from dexmani_real.configs.real import XHandConfig
from dexmani_real.robots.authority import MotionAuthority
from dexmani_real.robots.errors import OperationCancelled
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.robots.xhand.process import XHandProcess
from dexmani_real.ui.cli import ConfigParser, run_session_cli
from dexmani_real.utils import reject_if, require

def check_xhand(config: XHandConfig, cancel_requested) -> None:
    require(config.enabled, "请先启用 hand.enabled")

    def check_cancelled() -> None:
        reject_if(cancel_requested(), "XHand check cancelled", OperationCancelled)

    hand = XHandProcess(config, motion=MotionAuthority(), read_only=True)
    try:
        frame = hand.connect(check_abort=check_cancelled)

        print("XHand", hand.device_info)
        print("实测关节角 (deg)", np.rad2deg(frame["qpos"]).round(2).tolist())
        print("实测电流 (mA)", frame["current_ma"].tolist())
        print("温度原值", frame["temperature_raw"].tolist())
        if frame["tipboard_err"].any():
            print("tipboard_err", frame["tipboard_err"].tolist())

        for channel in TACTILE_CHANNELS:
            stamps_ns = frame[f"tactile_{channel}_timestamp_ns"]
            print(f"{channel} 有效指尖 {np.count_nonzero(stamps_ns)}/{len(stamps_ns)}")
    except OperationCancelled as exc:
        if type(exc) is not OperationCancelled or not cancel_requested():
            raise
    finally:
        hand.disconnect()

if __name__ == "__main__":
    runtime, _ = ConfigParser("只读 XHand 设备、关节和触觉状态，不发送动作或清零").options()
    raise SystemExit(run_session_cli(partial(check_xhand, runtime.hand)))
