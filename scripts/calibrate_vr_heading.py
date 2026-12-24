import signal
import time
from contextlib import closing
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from dexmani_real.calibration.vr_heading import estimate_heading
from dexmani_real.geometry.pose import WXYZ_TO_XYZW
from dexmani_real.teleoperators.vr.stream import iter_vr_events
from dexmani_real.ui.audio import play_wav
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import require, utc_now
from dexmani_real.utils.io import write_json


class _ReadDeadline(Exception):
    """终止一直收到 TCP 半包、无法触发 SDK 空闲超时的读取。"""


def _read_poses(events, timeout_s, *, first_only=False):
    def expire(*_):
        raise _ReadDeadline

    poses = []
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        for event in events:
            if event is not None and event.wrist_recv_ts_ns <= time.monotonic_ns():
                poses.append(event)
                if first_only:
                    break
    except _ReadDeadline:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return poses


def calibrate_heading(runtime, ref):
    vr, config = runtime.vr, runtime.calibration.vr_heading
    target = "面朝" if ref == "head" else "伸直右臂指向"
    print(f"HTS {vr.transport} {vr.host}:{vr.port}，请{target}机器人 +X 方向，启动追踪。")
    with closing(iter_vr_events(vr, source=ref, running=lambda: True)) as events:
        if not _read_poses(events, config.tracking_timeout_s, first_only=True):
            raise TimeoutError(f"等待 {ref} 姿态超时")
        print(f"已收到有效位姿。准备 {config.prepare_s:g} 秒，随后保持静止 {config.duration_s:g} 秒。", flush=True)
        start = time.monotonic_ns() + int(config.prepare_s * 1e9)
        stop = start + int(config.duration_s * 1e9)
        poses = _read_poses(events, config.prepare_s + config.duration_s)

    frames = [p for p in poses if start <= p.wrist_recv_ts_ns < stop]
    require(frames, "未收到采样窗口内的有效位姿")
    stamps = np.array([p.wrist_recv_ts_ns for p in frames])
    quats = np.stack([p.wrist_quat_wxyz for p in frames])
    forwards = Rotation.from_quat(quats[:, WXYZ_TO_XYZW]).apply([1, 0, 0])
    theta, std, used = estimate_heading(forwards, stamps, config)
    stats = {"settings": asdict(config), "theta_deg": theta, "std_deg": std, "frames": len(used), "source": ref}
    stats.update(received_frames=len(stamps), inlier_receive_span_s=int(np.ptp(used)) / 1e9)
    stats["calibrated_at_utc"] = utc_now()
    path = write_json(stats, runtime.environment.calibration_root / "vr_transform.json")
    print(f"VR 朝向 {theta:.2f}°，σ={std:.2f}°，采用 {len(used)}/{len(stamps)} 帧，已保存到 {path}")
    play_wav("轴向已标定.wav")


if __name__ == "__main__":
    parser = ConfigParser("通过头显或手腕标定 VR 朝向")
    parser.add_argument("--ref", choices=("wrist", "head"), default="head")
    with parser.options() as (cfg, opts):
        calibrate_heading(cfg, opts["ref"])
