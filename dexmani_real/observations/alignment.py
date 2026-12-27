"""在线与离线共享同一拍可见的设备样本。时间都在主机单调时钟域。"""

from math import ceil
from typing import NamedTuple
import numpy as np
from dexmani_real.configs.real import FEEDBACK_CAPACITY, FEEDBACK_HZ
from dexmani_real.utils import reject_if, require

HISTORY_SAMPLES = 16  # 相机及默认工位的前史，单位为帧。

def history_lengths(arm_hz, arm_age_s, hand_age_s):
    """按反馈有效期保留插值左端点。超出半环的旧样本不可用，禁止外推。"""
    def joint(hz, age):
        return min(FEEDBACK_CAPACITY // 2, max(HISTORY_SAMPLES, ceil(hz * age) + 1))

    return {"arm": joint(arm_hz, arm_age_s), "hand": joint(FEEDBACK_HZ, hand_age_s), "camera": HISTORY_SAMPLES, "vr": 1, "cloud": 1}

class ObservationUnavailable(ValueError):
    """本拍所需来源缺失或过期。"""

class AlignedObservation(NamedTuple):
    values: dict[str, np.ndarray]
    reference_ns: int
    source_ns: int
    image_sequence: int
    expires_ns: int
    expiry_reason: str

def interpolate_joint(rows, ref, name, runtime, check_joint):
    stamps = rows["timestamp_ns"]
    j = stamps.searchsorted(np.uint64(ref))
    if j < len(rows) and int(stamps[j]) == ref:
        samples = rows[j:j + 1]
    else:
        reject_if(not j or j == len(rows), f"alignment_{name}_unbracketed", ObservationUnavailable)
        left, right = int(stamps[j - 1]), int(stamps[j])
        hz = runtime.arm.feedback_hz if name == "arm" else FEEDBACK_HZ
        reject_if(right - left > round(2e9 / hz), f"alignment_{name}_gap", ObservationUnavailable)
        samples = rows[j - 1:j + 1]
    if check_joint is not None:
        check_joint(name, samples)
    if len(samples) == 1:
        return samples["qpos"][0], ref
    a, b = samples["qpos"]
    return a + (b - a) * ((ref - left) / (right - left)), left

def _nearest(stamps, ref):
    i = stamps.searchsorted(np.uint64(ref))  # 等距时取较新帧。重复时间戳也优先使用最后发布的帧。
    if i and (i == len(stamps) or ref - int(stamps[i - 1]) < int(stamps[i]) - ref):
        return i - 1
    return stamps.searchsorted(stamps[i], "right") - 1

def rgbd_in_sync(camera, period_ns):
    return np.maximum(camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"]) - camera["timestamp_ns"] <= period_ns

def _camera_sample(camera, spec, ref, period, floor, anchor):
    stamps = camera[spec.camera_clock]
    if spec.hoi:
        require(anchor, "hoi_unavailable", ObservationUnavailable)
        reject_if(anchor < floor, "hoi_before_segment", ObservationUnavailable)
        i = int(anchor) - int(camera["sequence"][0])
        require(0 <= i < len(camera), "hoi_unavailable", ObservationUnavailable)
        ref = min(ref, int(stamps[i]))  # 跟踪结果不能换图。两个通道都不能比关节参考时间超前一拍以上。
        latest = max(camera["rgb_timestamp_ns"][i], camera["depth_timestamp_ns"][i])
        reject_if(latest > ref + period, "alignment_camera_gap", ObservationUnavailable)
    elif spec.camera_clock == "timestamp_ns":
        valid = rgbd_in_sync(camera, period)  # 重复通道可能对应多组深度。只在真实、同步且两个通道都可用的帧中选最近帧。
        valid &= (camera["rgb_timestamp_ns"] <= ref + period) & (camera["depth_timestamp_ns"] <= ref + period)
        candidates = np.flatnonzero(valid)
        require(len(candidates), "alignment_camera_gap", ObservationUnavailable)
        ref = min(ref, int(stamps[candidates[-1]]))
        i = candidates[_nearest(stamps[candidates], ref)]
    else:
        ref = min(ref, int(stamps[-1]))
        i = _nearest(stamps, ref)
    reject_if(abs(int(stamps[i]) - ref) > period, "alignment_camera_gap", ObservationUnavailable)
    return ref, int(camera["sequence"][i]), int(stamps[i])

def align_observation(tick, spec, read_range, *, hoi_sequence, check_joint=None):
    """按冻结序号读取 [start, stop) 窗口。插值右端可以晚于参考时间，必须已发布。"""
    runtime = spec.runtime
    now = ref = int(tick["cutoff_ns"])
    history = {}
    for name, length in spec.history_lengths.items():
        stop = int(tick[name + "_sequence"]) + 1
        data = history[name] = read_range(name, max(1, stop - length), stop)
        if not len(data) or data["available_ns"][-1] > now:
            raise ObservationUnavailable(f"alignment_{name}_unavailable")
        if name != "camera":
            ref = min(ref, int(data["timestamp_ns"][-1]))

    image = 0
    deadlines = []
    if "camera" in history:
        period_ns = round(1e9 / runtime.camera.fps)
        ref, image, stamp = _camera_sample(history["camera"], spec, ref, period_ns, tick["camera_floor"], hoi_sequence)
        age = runtime.execution.hoi_max_age_s if spec.hoi else runtime.camera.max_frame_age_s
        if spec.hoi and spec.needs_images:
            age = min(age, runtime.camera.max_frame_age_s)
        deadlines.append((stamp, age, "hoi_stale" if spec.hoi else "camera_source_stale"))
    values = {}
    for key in spec.joint_inputs:
        name = key.removesuffix("_qpos")
        values[key], stamp = interpolate_joint(history[name], ref, name, runtime, check_joint)
        deadlines.append((stamp, getattr(runtime, name).feedback_max_age_s, f"alignment_{name}_stale"))
    if spec.tactile_fields:
        hand = history["hand"]
        j = hand["timestamp_ns"].searchsorted(np.uint64(ref), "right") - 1
        for key, channel in spec.tactile_fields.items():
            reason = f"hand_tactile_{channel}_stale"
            reject_if(j < 0, reason, ObservationUnavailable)
            stamps_finger = hand[f"tactile_{channel}_timestamp_ns"][j]
            oldest = int(stamps_finger.min())
            reject_if(not oldest or stamps_finger.max() > ref, reason, ObservationUnavailable)
            values[key] = hand[f"tactile_{channel}"][j]
            deadlines.append((oldest, runtime.hand.tactile_max_age_s, reason))
    expiry, reason = min(((s + int(age * 1e9), reason) for s, age, reason in deadlines), default=(2**63 - 1, ""))
    reject_if(now >= expiry, reason, ObservationUnavailable)
    source = min((stamp for stamp, _, _ in deadlines), default=ref)
    return AlignedObservation(values, ref, source, image, expiry, reason)
