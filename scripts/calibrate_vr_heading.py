import signal
import time
from contextlib import closing
from itertools import islice
import numpy as np
from scipy.spatial.transform import Rotation
from dexmani_real.calibration.vr_heading import estimate_heading
from dexmani_real.teleop.stream import iter_vr_events
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require, utc_now
from dexmani_real.utils.io import write_json

class _ReadDeadline(Exception):
    """终止一直收到 TCP 半包、无法触发 SDK 空闲超时的读取。"""

def _read_poses(events, timeout_s: float):
    def expire(*_):
        raise _ReadDeadline

    poses = []
    previous_handler = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        poses.extend(events)
    except _ReadDeadline:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    return poses

def calibrate_heading(runtime) -> None:
    vr = runtime.vr
    config = runtime.calibration.vr_heading
    print(f"HTS {vr.transport} {vr.host}:{vr.port}，请面朝机器人 +X 方向，启动追踪。")

    with closing(iter_vr_events(vr, source="head", running=lambda: True)) as events:
        first_pose = _read_poses(islice(events, 1), config.tracking_timeout_s)
        require(first_pose, "等待头显姿态超时", TimeoutError)
        print(
            f"已收到有效位姿。准备 {config.prepare_s:g} 秒，随后保持静止 {config.duration_s:g} 秒。",
            flush=True,
        )

        start_ns = time.monotonic_ns() + int(config.prepare_s * 1e9)
        stop_ns = start_ns + int(config.duration_s * 1e9)
        poses = _read_poses(events, config.prepare_s + config.duration_s)

    # 读取覆盖准备期，按接收时间截取静止窗口。
    window_poses = [pose for pose in poses if start_ns <= pose["recv_ts_ns"] < stop_ns]
    require(window_poses, "未收到采样窗口内的有效位姿")

    recv_ns = np.array([pose["recv_ts_ns"] for pose in window_poses])
    quats_wxyz = np.stack([pose["head_quat_wxyz"] for pose in window_poses])
    forward_axes = Rotation.from_quat(quats_wxyz, scalar_first=True).apply([1, 0, 0])
    theta_deg, std_deg, inlier_count = estimate_heading(forward_axes, recv_ns, config)

    stats = {
        "settings": config.model_dump(),
        "theta_deg": theta_deg,
        "std_deg": std_deg,
        "frames": inlier_count,
        "source": "head",
        "calibrated_at_utc": utc_now(),
    }
    path = write_json(stats, runtime.environment.calibration_root / "vr_transform.json")
    print(
        f"VR 朝向 {theta_deg:.2f}°，σ={std_deg:.2f}°，"
        f"采用 {inlier_count}/{len(recv_ns)} 帧，已保存到 {path}"
    )
    play_wav("轴向已标定.wav")

if __name__ == "__main__":
    runtime, _ = ConfigParser("通过头显标定 VR 朝向").options()
    calibrate_heading(runtime)
