"""由 VR 水平前向标定机器人基座的朝向。"""

from __future__ import annotations

import math
import signal
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from dexmani_real.configs.perception.calibration import VRHeadingConfig
from dexmani_real.geometry.pose import WXYZ_TO_XYZW
from dexmani_real.paths import VR_TRANSFORM_PATH
from dexmani_real.teleoperators.vr.packets import VRSample
from dexmani_real.teleoperators.vr.stream import iter_vr_events
from dexmani_real.utils.io import write_json

if TYPE_CHECKING:
    from dexmani_real.configs.devices.sensors import VRConfig

# 接近竖直时水平投影退化，方向角没有定义。
MIN_FORWARD_NORM = 1e-6


@dataclass(frozen=True)
class HeadingCalibration:
    theta_deg: float
    std_deg: float
    inliers: np.ndarray

    @property
    def frames(self) -> int:
        return int(self.inliers.sum())


def _mean_heading(directions: np.ndarray, config: VRHeadingConfig) -> float:
    if len(directions) < config.min_samples:
        raise ValueError(f"VR heading requires at least {config.min_samples} valid samples")
    mean = directions.mean(axis=0)
    if np.linalg.norm(mean) < MIN_FORWARD_NORM:
        raise ValueError("VR samples have no stable mean heading")
    return np.arctan2(mean[1], mean[0])


def estimate_heading(forwards: np.ndarray, config: VRHeadingConfig) -> HeadingCalibration:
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
    valid[valid] = inliers
    return HeadingCalibration(float(np.rad2deg(theta)), float(deviation.std()), valid)


def save_vr_transform(
    calibration: HeadingCalibration,
    path: str | Path = VR_TRANSFORM_PATH,
    *,
    source: str,
    received_ns: np.ndarray,
    config: VRHeadingConfig,
) -> Path:
    if not 0 <= calibration.std_deg <= config.max_std_deg:
        raise ValueError(
            f"VR heading spread σ={calibration.std_deg:.2f}° (limit {config.max_std_deg:g}°). "
            "Calibration unchanged. Hold still and retry."
        )
    if received_ns.shape != calibration.inliers.shape:
        raise ValueError("VR heading sample and receive time counts differ")
    used = received_ns[calibration.inliers]
    if not len(used) or np.ptp(used) == 0:
        raise ValueError("VR heading inliers have zero receive span. Calibration unchanged.")
    return write_json(
        {
            "settings": asdict(config),
            "theta_deg": calibration.theta_deg,
            "std_deg": calibration.std_deg,
            "frames": calibration.frames,
            "inlier_unique_receive_times": len(np.unique(used)),
            "inlier_receive_span_s": int(np.ptp(used)) / 1e9,
            "source": source,
            "received_frames": len(received_ns),
            "unique_receive_times": len(np.unique(received_ns)),
            "receive_span_s": int(np.ptp(received_ns)) / 1e9,
            "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        path,
    )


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


def capture_headings(
    vr: VRConfig, *, source: Literal["head", "wrist"], config: VRHeadingConfig
) -> tuple[np.ndarray, np.ndarray] | None:
    """用同一条 HTS 连接等待首个有效姿态、准备并采样。首帧超时返回 None。"""
    with closing(iter_vr_events(vr, source=source, running=lambda: True)) as events:
        deadline_ns = time.monotonic_ns() + int(config.tracking_timeout_s * 1e9)
        for event in _events_until(events, deadline_ns):
            if isinstance(event, VRSample):
                print(
                    f"已收到有效位姿。准备 {config.prepare_s:g} 秒，随后保持静止 {config.duration_s:g} 秒。", flush=True
                )
                return _collect_headings(events, config)
    return None
