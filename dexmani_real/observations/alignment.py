"""在线与离线共享同一拍可见的设备样本。时间都在主机单调时钟域。"""

from math import ceil
from typing import NamedTuple
import numpy as np
from dexmani_real.configs.real import FEEDBACK_CAPACITY, FEEDBACK_HZ
from dexmani_real.utils import reject_if, require

HISTORY_SAMPLES = 16

def history_lengths(arm_hz, arm_age_s, hand_age_s):
    """按反馈有效期保留插值左端点。超出半环的旧样本不可用，禁止外推。"""

    def joint(hz, age):
        return min(FEEDBACK_CAPACITY // 2, max(HISTORY_SAMPLES, ceil(hz * age) + 1))

    return {
        "arm": joint(arm_hz, arm_age_s),
        "hand": joint(FEEDBACK_HZ, hand_age_s),
        "camera": HISTORY_SAMPLES,
        "vr": 1,
        "cloud": 1,
    }

class ObservationUnavailable(ValueError):
    """本拍所需来源缺失或过期。"""

class AlignedObservation(NamedTuple):
    values: dict[str, np.ndarray]
    reference_ns: int
    source_ns: int
    image_sequence: int
    expires_ns: int
    expiry_reason: str
    tactile_ns: dict[str, np.ndarray]

def _at_or_before(stamps, ref):
    # 同一来源时间可能发布多次，取冻结窗口中最后一条。
    return stamps.searchsorted(np.uint64(ref), "right") - 1

def interpolate_joint(rows, ref, name, runtime, check_joint):
    stamps = rows["timestamp_ns"]
    left = _at_or_before(stamps, ref)
    reject_if(left < 0, f"alignment_{name}_unbracketed", ObservationUnavailable)
    left_ns = int(stamps[left])
    if left_ns == ref:
        samples = rows[left:left + 1]
    else:
        reject_if(left + 1 == len(stamps), f"alignment_{name}_unbracketed", ObservationUnavailable)
        right_ns = int(stamps[left + 1])
        hz = runtime.arm.feedback_hz if name == "arm" else FEEDBACK_HZ
        reject_if(right_ns - left_ns > round(2e9 / hz), f"alignment_{name}_gap", ObservationUnavailable)
        right = _at_or_before(stamps, right_ns)
        samples = rows[left:left + 2] if right == left + 1 else rows[[left, right]]

    if check_joint is not None:
        check_joint(name, samples)
    if len(samples) == 1:
        return samples["qpos"][0], ref

    # 插值依赖两个端点，按较早样本检查时效。
    q0, q1 = samples["qpos"]
    q_ref = q0 + (q1 - q0) * ((ref - left_ns) / (right_ns - left_ns))
    return q_ref, left_ns

def _nearest(stamps, ref):
    # 等距时取较新帧。
    right = stamps.searchsorted(np.uint64(ref))
    if right and (right == len(stamps) or ref - int(stamps[right - 1]) < int(stamps[right]) - ref):
        return right - 1
    return _at_or_before(stamps, stamps[right])

def rgbd_in_sync(camera, period_ns):
    latest_ns = np.maximum(camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"])
    return latest_ns - camera["timestamp_ns"] <= period_ns

def _camera_sample(camera, spec, ref, period, floor, anchor):
    stamps_ns = camera[spec.camera_clock]
    if spec.hoi:
        # 跟踪结果必须与生成它的 RGB-D 帧配对。
        require(anchor, "hoi_unavailable", ObservationUnavailable)
        reject_if(anchor < floor, "hoi_before_segment", ObservationUnavailable)
        frame_idx = int(anchor) - int(camera["sequence"][0])
        require(0 <= frame_idx < len(camera), "hoi_unavailable", ObservationUnavailable)

        ref = min(ref, int(stamps_ns[frame_idx]))
        latest_ns = max(camera["rgb_timestamp_ns"][frame_idx], camera["depth_timestamp_ns"][frame_idx])
        reject_if(latest_ns > ref + period, "alignment_camera_gap", ObservationUnavailable)

    elif spec.camera_clock == "timestamp_ns":
        # 同一彩色帧可能配到多张深度图，先排除任一通道超前一拍以上的组合。
        valid = rgbd_in_sync(camera, period)
        valid &= (camera["rgb_timestamp_ns"] <= ref + period) & (camera["depth_timestamp_ns"] <= ref + period)
        candidates = np.flatnonzero(valid)
        require(len(candidates), "alignment_camera_gap", ObservationUnavailable)

        ref = min(ref, int(stamps_ns[candidates[-1]]))
        frame_idx = candidates[_nearest(stamps_ns[candidates], ref)]

    else:
        ref = min(ref, int(stamps_ns[-1]))
        frame_idx = _nearest(stamps_ns, ref)

    stamp_ns = int(stamps_ns[frame_idx])
    reject_if(abs(stamp_ns - ref) > period, "alignment_camera_gap", ObservationUnavailable)
    return ref, int(camera["sequence"][frame_idx]), stamp_ns

def align_observation(tick, spec, read_range, *, hoi_sequence, check_joint=None, calibration=None, payload=True):
    """按冻结序号读取 [start, stop) 窗口。插值右端可以晚于参考时间，必须已发布。"""
    runtime = spec.runtime
    cutoff_ns = ref_ns = int(tick["cutoff_ns"])
    history = {}
    sources = []
    tactile_ns = {}

    # 参与选帧的反馈流即使不提供模型输入，也必须在本拍可见且有效。
    for name, length in spec.history_lengths.items():
        stop_seq = int(tick[name + "_sequence"]) + 1
        rows = read_range(name, max(1, stop_seq - length), stop_seq)
        history[name] = rows
        if not len(rows) or rows["available_ns"][-1] > cutoff_ns:
            raise ObservationUnavailable(f"alignment_{name}_unavailable")
        if name != "camera":
            latest_ns = int(rows["timestamp_ns"][-1])
            ref_ns = min(ref_ns, latest_ns)
            if name in spec.clock_only:
                sources.append((latest_ns, getattr(runtime, name).feedback_max_age_s, f"alignment_{name}_stale"))

    image_sequence = 0
    if "camera" in history:
        period_ns = round(1e9 / runtime.camera.fps)
        ref_ns, image_sequence, sample_ns = _camera_sample(
            history["camera"], spec, ref_ns, period_ns, tick["camera_floor"], hoi_sequence,
        )

        max_age_s = runtime.execution.hoi_max_age_s if spec.hoi else runtime.camera.max_frame_age_s
        if spec.hoi and spec.needs_images:
            max_age_s = min(max_age_s, runtime.camera.max_frame_age_s)
        sources.append((sample_ns, max_age_s, "hoi_stale" if spec.hoi else "camera_source_stale"))

    def joint(name, stamp_ns):
        positions, sample_ns = interpolate_joint(history[name], stamp_ns, name, runtime, check_joint)
        sources.append((sample_ns, getattr(runtime, name).feedback_max_age_s, f"alignment_{name}_stale"))
        return positions

    values = {key: joint(key.removesuffix("_qpos"), ref_ns) for key in spec.joint_inputs}
    if spec.tactile_fields or spec.hand_current:
        # 电流和触觉只取参考时刻及之前的真实样本。
        hand = history["hand"]
        idx = _at_or_before(hand["timestamp_ns"], ref_ns)
        reject_if(idx < 0, "alignment_hand_unavailable", ObservationUnavailable)
        row = hand[idx]
        if spec.hand_current:
            sources.append((int(row["timestamp_ns"]), runtime.hand.feedback_max_age_s, "hand_current_stale"))
            if payload:
                values["hand_current_ma"] = row["current_ma"].astype(np.float32)

        if spec.tactile_fields and calibration is None:
            raise ObservationUnavailable("hand_tactile_uncalibrated")
        for key, channel in spec.tactile_fields.items():
            expiry_reason = f"hand_tactile_{channel}_stale"
            clock = f"tactile_{channel}_timestamp_ns"
            finger_ns = row[clock]
            oldest_ns = int(finger_ns.min())
            reject_if(oldest_ns < calibration.valid_from_ns, expiry_reason, ObservationUnavailable)
            sources.append((oldest_ns, runtime.hand.tactile_max_age_s, expiry_reason))
            if payload:
                values[key] = calibration.force(channel, row[f"tactile_{channel}"])
                tactile_ns[clock] = finger_ns

        if spec.paired_taxels:
            # 多指可共用同一来源时刻，逐个时刻插值后按指序展开。
            stamps = row["tactile_dense_timestamp_ns"].tolist()
            poses = {}
            for stamp in dict.fromkeys(stamps):
                shared = values if stamp == ref_ns else {}
                arm_qpos = shared["arm_qpos"] if "arm_qpos" in shared else joint("arm", stamp)
                hand_qpos = shared["hand_qpos"] if "hand_qpos" in shared else joint("hand", stamp)
                if payload:
                    poses[stamp] = np.concatenate((arm_qpos, hand_qpos))
            if payload:
                values["taxel_qpos"] = np.stack([poses[stamp] for stamp in stamps])

    # 各模态有效期不同，最早采样的来源未必最先过期。
    expires_ns, expiry_reason = min(
        ((stamp_ns + int(age_s * 1e9), reason) for stamp_ns, age_s, reason in sources),
        default=(2**63 - 1, ""),
    )
    reject_if(cutoff_ns >= expires_ns, expiry_reason, ObservationUnavailable)
    source_ns = min((stamp_ns for stamp_ns, _, _ in sources), default=ref_ns)
    return AlignedObservation(values, ref_ns, source_ns, image_sequence, expires_ns, expiry_reason, tactile_ns)
