"""VR 朝向估计、统计与基座对齐。"""

import logging
import math
import signal
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from dexmani_real.configs.sensor import VRConfig
from dexmani_real.devices.vr.preprocessor import VRSample, rotation_to_flu
from dexmani_real.devices.vr.streamer import iter_vr_events
from dexmani_real.geometry.pose import WXYZ_TO_XYZW
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.utils.io import write_json

PREPARE_S = 6.0
TRACKING_DATA_TIMEOUT_S = 120.0
MIN_HEADING_SAMPLES = 30
MIN_FORWARD_NORM = 1e-6
# 手移 20 cm、默认增益 0.7 时，2° 对应约 4.9 mm 横向偏差。
MAX_HEADING_STD_DEG = 2.0


@dataclass(frozen=True)
class HeadingCalibration:
    theta_deg: float
    std_deg: float
    max_deviation_deg: float
    frames: int


def estimate_heading(forwards: np.ndarray) -> HeadingCalibration:
    directions = forwards[:, :2]
    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(directions).all(axis=1) & (norms >= MIN_FORWARD_NORM)
    directions = directions[valid] / norms[valid, None]
    if len(directions) < MIN_HEADING_SAMPLES:
        raise ValueError("not enough horizontal VR heading samples")
    mean = directions.mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR samples have no stable mean heading")

    angles = np.arctan2(directions[:, 1], directions[:, 0])
    center = np.arctan2(mean[1], mean[0])
    delta = np.angle(np.exp(1j * (angles - center)))
    inliers = np.abs(delta) <= max(1e-12, 3 * np.sqrt(np.mean(delta**2)))
    if np.count_nonzero(inliers) < MIN_HEADING_SAMPLES:
        raise ValueError("not enough VR heading inliers")
    mean = directions[inliers].mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR inliers have no stable mean heading")
    theta = np.arctan2(mean[1], mean[0])
    deviation = np.rad2deg(np.angle(np.exp(1j * (angles[inliers] - theta))))
    return HeadingCalibration(
        float(np.rad2deg(theta)), float(deviation.std()), float(np.abs(deviation).max()), int(inliers.sum())
    )


def save_vr_transform(calibration: HeadingCalibration, path: str | Path = VR_TRANSFORM_PATH) -> Path:
    if not 0 <= calibration.std_deg <= MAX_HEADING_STD_DEG:
        raise ValueError(
            f"VR heading spread σ={calibration.std_deg:.2f}° (limit {MAX_HEADING_STD_DEG:g}°). "
            "Calibration unchanged. Hold still and retry."
        )
    return write_json({"theta_deg": calibration.theta_deg}, path)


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


def _read_heading(sample: VRSample) -> np.ndarray | None:
    try:
        return rotation_to_flu(sample.pose)
    except ValueError as exc:
        logging.getLogger(__name__).warning("Invalid VR heading rejected: %s", exc)
        return None


def _collect_headings(events, duration_s: float) -> np.ndarray:
    """摆位和采集共用一条连接，按 SDK 的主机接收时刻截取采样窗口。"""
    from hand_tracking_sdk import TransportDisconnectedError
    from scipy.spatial.transform import Rotation

    start_ns = time.monotonic_ns() + int(PREPARE_S * 1e9)
    deadline_ns = start_ns + int(duration_s * 1e9)
    forwards = []
    last_count = None
    for event in _events_until(events, deadline_ns):
        if isinstance(event, TransportDisconnectedError):
            raise event
        now_ns = time.monotonic_ns()
        count = max(0, math.ceil((start_ns - now_ns) / 1e9))
        if count <= 3 and count != last_count:
            print(f"  {count}..." if count else f"  Collecting {duration_s:g}s (hold still)...", flush=True)
            last_count = count
        if not isinstance(event, VRSample) or not start_ns <= event.pose_recv_ts_ns < deadline_ns:
            continue
        if event.pose_recv_ts_ns <= now_ns and (quaternion := _read_heading(event)) is not None:
            forwards.append(Rotation.from_quat(quaternion[WXYZ_TO_XYZW]).apply([1, 0, 0]))
    return np.asarray(forwards, dtype=np.float64).reshape(-1, 3)


def capture_headings(config: VRConfig, *, source: Literal["head", "wrist"], duration_s: float) -> np.ndarray | None:
    """用同一条 HTS 连接等待首个有效姿态、准备并采样。首帧超时返回 None。"""
    with closing(iter_vr_events(config, source=source, running=lambda: True)) as events:
        deadline_ns = time.monotonic_ns() + int(TRACKING_DATA_TIMEOUT_S * 1e9)
        for event in _events_until(events, deadline_ns):
            if isinstance(event, VRSample) and _read_heading(event) is not None:
                print(f"已收到有效位姿。准备 {PREPARE_S:g} 秒，随后保持静止 {duration_s:g} 秒。", flush=True)
                return _collect_headings(events, duration_s)
    return None
