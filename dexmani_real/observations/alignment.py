"""在线与离线共享同一拍可见的设备样本。时间都在主机单调时钟域。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from dexmani_real.configs.devices.xhand import FEEDBACK_PERIOD_NS

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.observations.spec import ObservationSpec

# 25/30 Hz 下保留超过半秒，覆盖反馈、触觉和跟踪的有效期。
HISTORY_SAMPLES = 16


class ObservationUnavailable(ValueError):
    """本拍所需来源缺失或过期。"""


@dataclass(slots=True)
class AlignedObservation:
    values: dict[str, np.ndarray]
    reference_ns: int
    source_ns: int
    image_sequence: int
    expires_ns: int
    expiry_reason: str


def interpolate_joint(rows, ref, name, runtime, *, warnings=None):
    stamps = rows["timestamp_ns"]
    j = bisect_left(stamps, ref)
    exact = j < len(rows) and stamps[j] == ref
    if warnings is not None and name == "hand":
        used = rows[j if exact else max(0, j - 1) : j + 1]
        if used["overcurrent"].any() or used["overcurrent_joint_mask"].any():
            warnings.add("hand_qpos")
    if exact:
        return rows[j]["qpos"], ref
    if not j or j == len(rows):
        raise ObservationUnavailable(f"alignment_{name}_unbracketed")
    left, right = int(stamps[j - 1]), int(stamps[j])
    period = round(1e9 / runtime.arm.feedback_hz) if name == "arm" else FEEDBACK_PERIOD_NS
    if right - left > 2 * period:
        raise ObservationUnavailable(f"alignment_{name}_gap")
    a, b = rows["qpos"][j - 1 : j + 1]
    return a + (b - a) * ((ref - left) / (right - left)), left


def _nearest(stamps, ref):
    # 等距时取较新帧。重复时间戳也优先使用最后发布的帧。
    i = bisect_left(stamps, ref)
    if i and (i == len(stamps) or ref - int(stamps[i - 1]) < int(stamps[i]) - ref):
        return i - 1
    return bisect_right(stamps, stamps[i], lo=i + 1) - 1


def rgbd_in_sync(camera, period_ns):
    """timestamp_ns 是较早的通道时间。标注、跟踪和场景云使用相同的配对上限。"""
    later = np.maximum(camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"])
    return later - camera["timestamp_ns"] <= period_ns


def _camera_sample(camera, spec: ObservationSpec, ref, period, floor, anchor):
    stamps = camera[spec.camera_clock]
    if spec.hoi:
        if not anchor or anchor < floor:
            raise ObservationUnavailable("hoi_unavailable")
        i = int(anchor) - int(camera["sequence"][0])
        if not 0 <= i < len(camera):
            raise ObservationUnavailable("hoi_unavailable")
        # 跟踪结果不能换图。两个通道都不能比关节参考时间超前一拍以上。
        ref = min(ref, int(stamps[i]))
        if max(camera["rgb_timestamp_ns"][i], camera["depth_timestamp_ns"][i]) > ref + period:
            raise ObservationUnavailable("alignment_camera_gap")
    elif spec.camera_clock == "timestamp_ns":
        # 重复通道可能对应多组深度。只在真实、同步且两个通道都可用的帧中选最近帧。
        valid = rgbd_in_sync(camera, period)
        valid &= (camera["rgb_timestamp_ns"] <= ref + period) & (camera["depth_timestamp_ns"] <= ref + period)
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            raise ObservationUnavailable("alignment_camera_gap")
        ref = min(ref, int(stamps[candidates[-1]]))
        i = candidates[_nearest(stamps[candidates], ref)]
    else:
        ref = min(ref, int(stamps[-1]))
        i = _nearest(stamps, ref)
    if abs(int(stamps[i]) - ref) > period:
        raise ObservationUnavailable("alignment_camera_gap")
    return ref, int(camera["sequence"][i]), int(stamps[i])


def visible_samples(tick, streams, names):
    """截到控制拍冻结的序号，在线和离线都只允许同样长度的历史。"""
    now = int(tick["cutoff_ns"])
    visible = {}
    for name in names:
        data = streams[name]
        end = int(tick[name + "_sequence"]) - int(data["sequence"][0]) + 1 if len(data) else 0
        if not 0 < end <= len(data) or data["available_ns"][end - 1] > now:
            raise ObservationUnavailable(f"alignment_{name}_unavailable")
        visible[name] = data[max(0, end - HISTORY_SAMPLES) : end]

    return visible


def align_observation(
    tick,
    streams: dict[str, np.ndarray],
    spec: ObservationSpec,
    runtime: RealConfig,
    *,
    hoi_sequence: int | None = None,
    warnings: set[str] | None = None,
) -> AlignedObservation:
    """只按模型依赖选共同参考时间。插值右端可以晚于参考时间，必须已发布。"""
    now = int(tick["cutoff_ns"])
    visible = visible_samples(tick, streams, spec.streams)
    ref = now
    for name, rows in visible.items():
        if name != "camera":
            ref = min(ref, int(rows["timestamp_ns"][-1]))
    image = 0
    deadlines = []
    if "camera" in visible:
        ref, image, stamp = _camera_sample(
            visible["camera"], spec, ref, round(1e9 / runtime.camera.fps), tick["camera_floor"], hoi_sequence
        )
        if spec.hoi:
            deadlines.append((stamp, runtime.execution.hoi_max_age_s, "hoi_stale"))
        if spec.use_camera_age:
            deadlines.append(
                (stamp, runtime.camera.max_frame_age_s, "hoi_stale" if spec.hoi else "camera_source_stale")
            )

    values = {}
    for key in spec.joint_inputs:
        name = key.removesuffix("_qpos")
        config = getattr(runtime, name)
        values[key], stamp = interpolate_joint(visible[name], ref, name, runtime, warnings=warnings)
        deadlines.append((stamp, config.feedback_max_age_s, f"alignment_{name}_stale"))

    if spec.tactile_fields:
        hand = visible["hand"]
        j = bisect_right(hand["timestamp_ns"], ref) - 1
        row = hand[j] if j >= 0 else None
        for key, channel in spec.tactile_fields.items():
            reason = f"hand_tactile_{channel}_stale"
            if row is None:
                raise ObservationUnavailable(reason)
            stamps_finger = row[f"tactile_{channel}_timestamp_ns"]
            if not stamps_finger.all() or stamps_finger.max() > ref:
                raise ObservationUnavailable(reason)
            if warnings is not None and row[f"tactile_{channel}_overcurrent"].any():
                warnings.add(key)
            values[key] = row[f"tactile_{channel}"]
            deadlines.append((int(stamps_finger.min()), runtime.hand.tactile_max_age_s, reason))

    expiry, reason = min(((s + int(age * 1e9), reason) for s, age, reason in deadlines), default=(2**63 - 1, ""))
    if now >= expiry:
        raise ObservationUnavailable(reason)
    return AlignedObservation(values, ref, min((s for s, _, _ in deadlines), default=ref), image, expiry, reason)
