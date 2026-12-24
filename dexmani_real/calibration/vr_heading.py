"""由 VR 水平前向标定机器人基座的朝向。"""

from __future__ import annotations

import math
import signal
import time
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np

from dexmani_real.configs.real import VRHeadingConfig
from dexmani_real.geometry.pose import WXYZ_TO_XYZW
from dexmani_real.teleoperators.vr.stream import VRSample, iter_vr_events
from dexmani_real.utils import require
from dexmani_real.utils.io import write_json

# 接近竖直时水平投影退化，方向角没有定义。
MIN_FORWARD_NORM = 1e-6


def _mean_heading(directions: np.ndarray, config: VRHeadingConfig) -> float:
    if len(directions) < config.min_samples:
        raise ValueError(f"VR heading requires at least {config.min_samples} valid samples")
    mean = directions.mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR samples have no stable mean heading")
    return np.arctan2(mean[1], mean[0])


def estimate_heading(forwards: np.ndarray, stamps: np.ndarray, config: VRHeadingConfig):
    """水平朝向、角度标准差及最终内点的接收时间。角度单位为度。"""
    directions = forwards[:, :2]
    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(norms) & (norms >= MIN_FORWARD_NORM)
    directions = directions[valid] / norms[valid, None]
    center = _mean_heading(directions, config)
    angles = np.arctan2(directions[:, 1], directions[:, 0])
    # 用最短角差筛除离群帧，避免把跨越 ±π 的样本分到两侧。
    delta = np.angle(np.exp(1j * (angles - center)))
    inliers = np.abs(delta) <= max(1e-12, config.outlier_sigma * np.sqrt(np.mean(delta**2)))
    theta = _mean_heading(directions[inliers], config)
    deviation = np.rad2deg(np.angle(np.exp(1j * (angles[inliers] - theta))))
    std = float(deviation.std())
    if not 0 <= std <= config.max_std_deg:
        raise ValueError(f"VR heading spread σ={std:.2f}° exceeds {config.max_std_deg:g}°. Hold still and retry.")
    used = stamps[valid][inliers]
    require(np.ptp(used) > 0, "VR heading inliers have zero receive span. Calibration unchanged.")
    return float(np.rad2deg(theta)), std, used


class _ReadDeadline(Exception):
    """在 Linux 主线程中中止仍在等待半包的 SDK 读取。"""


def _events_until(events, deadline_ns: int):
    """仅在阻塞读取期间使用进程闹钟。采样窗口正常结束时停止迭代。"""
    from hand_tracking_sdk import TransportDisconnectedError

    def expire(_signum, _frame):
        raise _ReadDeadline

    while (remaining_ns := deadline_ns - time.monotonic_ns()) > 0:
        previous = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining_ns / 1e9)
            event = next(events)
        except _ReadDeadline:
            return
        except StopIteration as exc:
            raise TransportDisconnectedError("VR receiver stopped during calibration") from exc
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        # 末次读取已观测到的断线仍要交给标定流程处理。
        if isinstance(event, TransportDisconnectedError) or time.monotonic_ns() < deadline_ns:
            yield event


def _collect_headings(events, config: VRHeadingConfig) -> tuple[np.ndarray, np.ndarray]:
    """摆位和采集共用一条连接，按 SDK 的主机接收时刻截取采样窗口。"""
    from hand_tracking_sdk import TransportDisconnectedError
    from scipy.spatial.transform import Rotation

    start_ns = time.monotonic_ns() + int(config.prepare_s * 1e9)
    deadline_ns = start_ns + int(config.duration_s * 1e9)
    forwards, received = [], []
    last_count = None
    for event in _events_until(events, deadline_ns):
        if isinstance(event, TransportDisconnectedError):
            raise event
        now_ns = time.monotonic_ns()
        count = max(0, math.ceil((start_ns - now_ns) / 1e9))
        if count <= 3 and count != last_count:
            print(f"  {count}..." if count else f"  Collecting {config.duration_s:g}s (hold still)...", flush=True)
            last_count = count
        if not isinstance(event, VRSample) or not start_ns <= event.pose_recv_ts_ns < deadline_ns:
            continue
        if event.pose_recv_ts_ns <= now_ns:
            forwards.append(Rotation.from_quat(event.quat_wxyz[WXYZ_TO_XYZW]).apply([1, 0, 0]))
            received.append(event.pose_recv_ts_ns)
    return np.asarray(forwards, dtype=np.float64).reshape(-1, 3), np.asarray(received, dtype=np.int64)


def calibrate_heading(vr, config, ref, output):
    from dexmani_real.ui.audio import play_wav

    target = "面朝" if ref == "head" else "伸直右臂指向"
    print(f"HTS {vr.transport} {vr.host}:{vr.port}，请{target}机器人 +X 方向，启动追踪。")
    with closing(iter_vr_events(vr, source=ref, running=lambda: True)) as events:
        deadline_ns = time.monotonic_ns() + int(config.tracking_timeout_s * 1e9)
        if not any(isinstance(event, VRSample) for event in _events_until(events, deadline_ns)):
            raise TimeoutError(f"等待 {ref} 姿态超时")
        print(f"已收到有效位姿。准备 {config.prepare_s:g} 秒，随后保持静止 {config.duration_s:g} 秒。", flush=True)
        forwards, stamps = _collect_headings(events, config)

    theta, std, used = estimate_heading(forwards, stamps, config)
    path = write_json(
        {
            "settings": asdict(config),
            "theta_deg": theta,
            "std_deg": std,
            "frames": len(used),
            "inlier_receive_span_s": int(np.ptp(used)) / 1e9,
            "source": ref,
            "received_frames": len(stamps),
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        output,
    )
    print(f"VR 朝向 {theta:.2f}°，σ={std:.2f}°，采用 {len(used)}/{len(stamps)} 帧，已保存到 {path}")
    play_wav("轴向已标定.wav")
