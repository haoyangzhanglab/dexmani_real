"""先验收整轮 Raw，再按实际提交者确定监督区间。"""
import numpy as np
from dexmani_real.datasets.raw.actions import hand_confirmed
from dexmani_real.datasets.raw.schema import STREAM_DTYPES, RawDataError, interruption_reason, raw_input, reject_first, require_raw
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils import sampling_period_ns

SUPERVISION_SOURCES = {"human": {"teleop": b"teleop", "dagger_intervention": b"expert"}, "policy": {"policy_rollout": b"policy"}}
CONTROL_SOURCES = {
    "teleop": {b"EXPERT": b"teleop"}, "policy_rollout": {b"POLICY": b"policy"},
    "dagger_intervention": {b"EXPERT": b"expert", b"POLICY": b"policy"},
}
HOLD_REASONS = (b"arm_hold_pending", b"expert_paused", b"vr_wait", b"return_pending", b"prediction_pending", b"discard_pending",
                b"control_changed", b"hoi_before_segment")

def validate_streams(reader, runtime):
    names = set(reader.recorded_streams)
    require_raw(names <= STREAM_DTYPES.keys() and "arm" in names, "invalid recorded streams")
    if reader.meta["collection_source"] != "policy_rollout":
        require_raw("vr" in names, "missing recorded VR stream")
    require_raw(set(reader.datasets) == names | ({"depth"} if "camera" in names else set()), "recorded streams mismatch")
    require_raw(("hand" in names) == reader.hand_enabled and ("overcurrent" in names) == reader.hand_enabled,
                "hand streams mismatch")
    require_raw(
        set(reader.tactile_channels) <= set(TACTILE_CHANNELS) and (reader.hand_enabled or not reader.tactile_channels),
        "invalid tactile channels")
    max_age = {
        "arm": runtime.arm.feedback_max_age_s, "hand": runtime.hand.feedback_max_age_s, "camera": runtime.camera.max_frame_age_s,
        "cloud": runtime.execution.hoi_max_age_s, "vr": runtime.teleop.vr_stale_threshold_s
    }
    for name in sorted(names):
        try:
            data = reader.stream(name)
            if name != "overcurrent":
                validate_samples(reader, name, data, max_age[name], runtime)
        except RawDataError as exc:
            exc.device = "hand" if name == "overcurrent" else name
            raise

def _validate_control_feedback(reader, name, data):
    """求解可使用冻结观测之后的新反馈，但必须在提交前可见。"""
    active = np.flatnonzero(reader.action_mask)
    control = reader.ticks[f"control_{name}_sequence"][active]
    reject_first(control == 0, "missing_control_feedback", name, ticks=active)
    visible = data["available_ns"][control - data["sequence"][0]]
    reject_first(visible > reader.actions["attempt_ns"][active], "feedback_after_submission", name, stamps=visible, ticks=active)

def validate_samples(reader, name, data, max_age_s, runtime):
    """按设备原始时钟验收。插值前史留在 reader 中，验收从首拍引用的样本开始。"""
    ticks = reader.ticks
    cutoff = ticks["cutoff_ns"]
    sequence = ticks[name + "_sequence"]
    first = int(sequence[0] - data["sequence"][0])
    data = data[first:]
    latest = sequence - sequence[0]
    stamps = data["recv_ts_ns" if name == "vr" else "timestamp_ns"].astype(np.int64, copy=False)
    sources = stamps[latest]
    reject_first(cutoff - sources >= int(max_age_s * 1e9), name + "_source_stale", name, stamps=sources)

    def check(mask, reason, *, start=0):
        if mask.any():
            i = start + int(mask.argmax())
            tick = min(int(cutoff.searchsorted(data["available_ns"][i])), len(ticks) - 1)
            raise RawDataError(reason, tick=tick, device=name, timestamp_ns=int(stamps[i]))

    if name in ("arm", "hand"):
        _validate_control_feedback(reader, name, data)
        check(~np.isfinite(data["qpos"]).all(axis=1), "invalid_joint_feedback")
        if name == "arm":
            check(~np.isfinite(data["qvel"]).all(axis=1), "invalid_joint_velocity")
            return
        max_tactile_age_ns = int(runtime.hand.tactile_max_age_s * 1e9)
        for channel in reader.tactile_channels:
            key = "tactile_" + channel
            times = data[key + "_timestamp_ns"].astype(np.int64, copy=False)
            check(~np.isfinite(data[key]).reshape(len(data), -1).all(axis=1), key + "_invalid")
            oldest = times[latest].min(axis=1)
            reject_first((oldest == 0) | (cutoff - oldest >= max_tactile_age_ns), key + "_stale", name, stamps=oldest)
    elif name == "vr":
        _validate_vr(data, stamps, reader.hand_enabled, check)
    elif name == "camera":
        check(~rgbd_in_sync(data, sampling_period_ns(reader.camera_fps)), "rgbd_desync")
        frames = data[:int(latest[-1]) + 1]
        for field in ("color_frame_number", "depth_frame_number"):
            check(np.diff(frames[field]) > 1, field + "_gap", start=1)
    elif name == "cloud":
        _validate_cloud(reader, data, first, check)

def _validate_vr(data, stamps, hand_enabled, check):
    for field in ("wrist_pos", "wrist_quat_wxyz", "landmarks"):
        check(~np.isfinite(data[field]).reshape(len(data), -1).all(axis=1), "invalid_" + field)
    check(~data["wrist_quat_wxyz"].any(axis=1), "zero_wrist_quaternion")
    wrist = data["wrist_recv_ts_ns"]
    hand = data["landmarks_recv_ts_ns"] if hand_enabled else wrist
    check((np.minimum(wrist, hand) != stamps) | (np.maximum(wrist, hand) > data["available_ns"]), "invalid_vr_clock")

def _validate_cloud(reader, data, first, check):
    camera = reader.stream("camera")["sequence"]
    check((data["sequence_id"] < camera[0]) | (data["sequence_id"] > camera[-1]), "missing_cloud_source")
    clouds = reader.datasets["cloud"].fields("object_pointcloud")
    for start in range(0, len(data), 64):
        points = clouds[first + start:first + start + 64]
        valid = np.isfinite(points).all(axis=(1, 2)) & points.any(axis=(1, 2))
        check(~valid, "invalid_cloud", start=start)

def validate_control(reader, collection):
    ticks, actions, commands = reader.ticks, reader.actions, reader.commands
    for event in reader.events:
        name = event["name"].decode()
        if collection == "teleop" and name == "clutch":
            device = "vr"
        elif name.startswith(("camera_source_", "tactile_")) and name.endswith(("_stale", "_unavailable")):
            device = "hand" if name.startswith("tactile_") else "camera"
        else:
            continue
        raise RawDataError(name, tick=int(event["tick"]), timestamp_ns=int(event["timestamp_ns"]), device=device)
    reject_first(commands["stage"] != b"complete", "incomplete_submission", "control", ticks=commands["tick"],
                 stamps=commands["attempt_ns"])
    holds = commands[commands["kind"] == b"hand_hold"]
    reject_first(~hand_confirmed(holds), "hand_hold_unconfirmed", "hand", ticks=holds["tick"], stamps=holds["attempt_ns"])
    active = reader.action_mask
    reasons = reader.rejection
    bad = active & (reasons != "")
    if bad.any():
        i = int(bad.argmax())
        reason = str(reasons[i])
        raise RawDataError(reason, tick=i, device=reason.split("_")[0])
    phase = ticks["phase"]
    valid = (phase == b"HOLD") & ~active & (collection == "dagger_intervention")
    for state, owner in CONTROL_SOURCES[collection].items():
        valid |= (phase == state) & (~active | (actions["source"] == owner))
    reject_first(~valid, "unexpected_control_source", "control")
    # 首个 VR 包建立配对基准，首次推理可跨拍。进入连续控制后禁止以等待名义删帧。
    skip = ticks["skip_reason"]
    waiting = (phase == b"HOLD") & np.isin(skip, HOLD_REASONS)
    waiting[-1] |= skip[-1] == b"stopped_before_submit"
    start = int(active.argmax()) if active.any() else len(ticks)
    waiting[:start] |= skip[:start] == (b"vr_start" if collection == "teleop" else b"prediction_pending")
    missing = ~active & ~waiting
    if missing.any():
        i = int(missing.argmax())
        reason = skip[i].decode() or "missing_action"
        raise RawDataError(reason, tick=i, device="vr" if reason.startswith("vr_") else "control")
    reject_first(active & (skip != b""), "conflicting_action_and_skip", "control")
    reject_first(np.r_[False, reader.boundaries.gaps], "control_gap", "control")
    changed = phase[1:] != phase[:-1]
    reject_first(np.r_[False, changed & (np.diff(ticks["generation"]) <= 0)], "unmarked_handoff", "control")
    reject_first(np.r_[False, active[1:] & active[:-1] & ~changed & reader.boundaries.breaks], "unexpected_hold", "control")

@raw_input()
def training_mask(reader, runtime, supervision) -> np.ndarray | None:
    """按 Raw 拍号选择监督行。仅无专家介入的合格 DAgger 轮可以正常跳过。"""
    source = reader.source_metadata
    if issue := interruption_reason(source):
        raise RawDataError(issue, tick=source["failure_tick"], device="control")
    collection = source["collection_source"]
    if supervision is None:
        mask = reader.action_mask
    else:
        owner = SUPERVISION_SOURCES[supervision].get(collection)
        require_raw(owner is not None, f"{collection} outside --supervision {supervision}")
        mask = reader.actions["source"] == owner
    validate_streams(reader, runtime)
    validate_control(reader, collection)
    if mask.any():
        return mask
    require_raw(collection == "dagger_intervention" and supervision == "human", "no_actions")
    return None
