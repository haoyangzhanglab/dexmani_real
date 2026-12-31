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
    # 在线 RGB 观测还携带彩色帧号，帧组序号 image_sequence 单独保留。
    values: dict[str, np.ndarray | int]
    reference_ns: int
    source_ns: int
    image_sequence: int
    hand_sample_sequence: int
    expires_ns: int
    expiry_reason: str

def _at_or_before(stamps_ns, ref_ns):
    # 同一来源时间可能发布多次，取冻结窗口中最后一条。
    return stamps_ns.searchsorted(np.uint64(ref_ns), "right") - 1

def interpolate_joint(rows, ref, name, runtime, check_joint):
    stamps_ns = rows["timestamp_ns"]
    left_idx = _at_or_before(stamps_ns, ref)
    reject_if(left_idx < 0, f"alignment_{name}_unbracketed", ObservationUnavailable)

    left_ns = int(stamps_ns[left_idx])
    if left_ns == ref:
        samples = rows[left_idx:left_idx + 1]
    else:
        reject_if(left_idx + 1 == len(stamps_ns), f"alignment_{name}_unbracketed", ObservationUnavailable)
        right_ns = int(stamps_ns[left_idx + 1])
        hz = runtime.arm.feedback_hz if name == "arm" else FEEDBACK_HZ
        reject_if(right_ns - left_ns > round(2e9 / hz), f"alignment_{name}_gap", ObservationUnavailable)

        # 右端时间可能重复发布。取最后一条，相邻时直接切片。
        right_idx = _at_or_before(stamps_ns, right_ns)
        samples = (
            rows[left_idx:left_idx + 2] if right_idx == left_idx + 1
            else rows[[left_idx, right_idx]]
        )

    if check_joint is not None:
        check_joint(name, samples)
    if len(samples) == 1:
        return samples["qpos"][0], ref

    # 插值依赖两个端点，按较早样本检查时效。
    q0, q1 = samples["qpos"]
    q_ref = q0 + (q1 - q0) * ((ref - left_ns) / (right_ns - left_ns))
    return q_ref, left_ns

def _nearest(stamps_ns, ref_ns):
    # 参考时刻受末帧限制，保证右端点存在。等距时优先较新帧。
    ref_ns = min(ref_ns, int(stamps_ns[-1]))
    right = stamps_ns.searchsorted(np.uint64(ref_ns))
    if right and ref_ns - int(stamps_ns[right - 1]) < int(stamps_ns[right]) - ref_ns:
        return ref_ns, right - 1
    return ref_ns, _at_or_before(stamps_ns, stamps_ns[right])

def rgbd_in_sync(camera, period_ns):
    latest_ns = np.maximum(camera["rgb_timestamp_ns"], camera["depth_timestamp_ns"])
    return latest_ns - camera["timestamp_ns"] <= period_ns

def _camera_sample(camera, spec, ref_ns, period_ns, first_seq, hoi_seq):
    stamps_ns = camera[spec.camera_clock]
    if spec.hoi:
        # 跟踪结果必须与生成它的 RGB-D 帧配对。
        require(hoi_seq, "hoi_unavailable", ObservationUnavailable)
        reject_if(hoi_seq < first_seq, "hoi_before_segment", ObservationUnavailable)
        frame_idx = int(hoi_seq) - int(camera["sequence"][0])
        require(0 <= frame_idx < len(camera), "hoi_unavailable", ObservationUnavailable)

        ref_ns = min(ref_ns, int(stamps_ns[frame_idx]))
        latest_ns = max(camera["rgb_timestamp_ns"][frame_idx], camera["depth_timestamp_ns"][frame_idx])
        reject_if(latest_ns > ref_ns + period_ns, "alignment_camera_gap", ObservationUnavailable)

    elif spec.camera_clock == "timestamp_ns":
        # 同一彩色帧可能配到多张深度图，先排除任一通道超前一拍以上的组合。
        valid = rgbd_in_sync(camera, period_ns)
        valid &= (
            (camera["rgb_timestamp_ns"] <= ref_ns + period_ns)
            & (camera["depth_timestamp_ns"] <= ref_ns + period_ns)
        )
        candidates = np.flatnonzero(valid)
        require(len(candidates), "alignment_camera_gap", ObservationUnavailable)

        ref_ns, candidate_idx = _nearest(stamps_ns[candidates], ref_ns)
        frame_idx = candidates[candidate_idx]

    else:
        ref_ns, frame_idx = _nearest(stamps_ns, ref_ns)

    stamp_ns = int(stamps_ns[frame_idx])
    reject_if(abs(stamp_ns - ref_ns) > period_ns, "alignment_camera_gap", ObservationUnavailable)
    return ref_ns, int(camera["sequence"][frame_idx]), stamp_ns

def _hand_sample(hand, ref_ns, spec, calibration, sources):
    """电流和触觉不能插值，须取参考时刻及之前的最后一条实测。"""
    runtime = spec.runtime
    index = _at_or_before(hand["timestamp_ns"], ref_ns)
    reject_if(index < 0, "alignment_hand_unavailable", ObservationUnavailable)
    row = hand[index]
    sequence = int(row["sequence"])

    if spec.hand_current:
        sources.append((int(row["timestamp_ns"]), runtime.hand.feedback_max_age_s, "hand_current_stale"))

    if spec.tactile_fields and calibration is None:
        raise ObservationUnavailable("hand_tactile_uncalibrated")

    for channel in spec.tactile_fields.values():
        expiry_reason = f"hand_tactile_{channel}_stale"
        oldest_ns = int(row[f"tactile_{channel}_timestamp_ns"].min())
        reject_if(oldest_ns < calibration.valid_from_ns, expiry_reason, ObservationUnavailable)
        sources.append((oldest_ns, runtime.hand.tactile_max_age_s, expiry_reason))

    return row, sequence

def align_observation(
    tick, spec, read_range,
    *, hoi_sequence, check_joint=None, calibration=None, payload=True,
):
    """插值右端可晚于参考时间，但不能使用冻结窗口外的样本。"""
    runtime = spec.runtime
    cutoff_ns = ref_ns = int(tick["cutoff_ns"])
    history = {}
    sources = []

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
                sources.append((
                    latest_ns,
                    getattr(runtime, name).feedback_max_age_s,
                    f"alignment_{name}_stale",
                ))

    image_sequence = 0
    if "camera" in history:
        period_ns = round(1e9 / runtime.camera.fps)
        ref_ns, image_sequence, sample_ns = _camera_sample(
            history["camera"], spec, ref_ns, period_ns,
            first_seq=tick["camera_floor"],
            hoi_seq=hoi_sequence,
        )
        sources.append((
            sample_ns,
            spec.camera_max_age_s,
            "hoi_stale" if spec.hoi else "camera_source_stale",
        ))

    def joint(name, stamp_ns):
        positions, sample_ns = interpolate_joint(history[name], stamp_ns, name, runtime, check_joint)
        sources.append((sample_ns, getattr(runtime, name).feedback_max_age_s, f"alignment_{name}_stale"))
        return positions

    values = {key: joint(key.removesuffix("_qpos"), ref_ns) for key in spec.joint_inputs}

    hand_sample_sequence = 0
    if spec.needs_hand_sample:
        row, hand_sample_sequence = _hand_sample(history["hand"], ref_ns, spec, calibration, sources)

        if spec.paired_taxels:
            # 多指可能共用时间戳，每个时刻只插值一次，再恢复指序。
            finger_times_ns = row["tactile_dense_timestamp_ns"].tolist()
            qpos_by_ns = {}
            for finger_ns in dict.fromkeys(finger_times_ns):
                at_ref = values if finger_ns == ref_ns else {}
                arm_qpos = at_ref["arm_qpos"] if "arm_qpos" in at_ref else joint("arm", finger_ns)
                hand_qpos = at_ref["hand_qpos"] if "hand_qpos" in at_ref else joint("hand", finger_ns)
                if payload:
                    qpos_by_ns[finger_ns] = np.concatenate((arm_qpos, hand_qpos))

            if payload:
                values["taxel_qpos"] = np.stack([qpos_by_ns[finger_ns] for finger_ns in finger_times_ns])

    # 各模态有效期不同，最早采样的来源未必最先过期。
    expires_ns, expiry_reason = min(
        ((stamp_ns + int(age_s * 1e9), reason) for stamp_ns, age_s, reason in sources),
        default=(2**63 - 1, ""),
    )
    reject_if(cutoff_ns >= expires_ns, expiry_reason, ObservationUnavailable)
    source_ns = min((stamp_ns for stamp_ns, _, _ in sources), default=ref_ns)
    return AlignedObservation(
        values,
        reference_ns=ref_ns,
        source_ns=source_ns,
        image_sequence=image_sequence,
        hand_sample_sequence=hand_sample_sequence,
        expires_ns=expires_ns,
        expiry_reason=expiry_reason,
    )
