"""按实际提交者选择监督行，整轮 Raw 通过验收后才能导出。"""
import numpy as np
from dexmani_real.datasets.raw import schema
from dexmani_real.datasets.raw.actions import hand_confirmed
from dexmani_real.datasets.raw.schema import RawDataError, raw_input, reject_first, require_raw
from dexmani_real.observations.alignment import rgbd_in_sync
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.utils import sample_is_fresh, sampling_period_ns

SUPERVISION_SOURCES = {
    "human": {"teleop": b"teleop", "dagger_intervention": b"expert"},
    "policy": {"policy_rollout": b"policy"},
}
CONTROL_SOURCES = {
    "teleop": {b"EXPERT": b"teleop"},
    "policy_rollout": {b"POLICY": b"policy"},
    "dagger_intervention": {b"EXPERT": b"expert", b"POLICY": b"policy"},
}
HOLD_REASONS = (
    b"arm_hold_pending", b"expert_paused", b"vr_wait", b"return_pending",
    b"prediction_pending", b"discard_pending", b"control_changed", b"hoi_before_segment",
)

def sample_age_limits(runtime) -> dict[str, float]:
    return {
        "arm": runtime.arm.feedback_max_age_s,
        "hand": runtime.hand.feedback_max_age_s,
        "camera": runtime.camera.max_frame_age_s,
        "cloud": runtime.execution.hoi_max_age_s,
        "vr": runtime.teleop.vr_stale_threshold_s,
        "tactile": runtime.hand.tactile_max_age_s,
    }

def validate_streams(reader, max_age):
    names = set(reader.recorded_streams)
    require_raw(names <= schema.STREAM_DTYPES.keys() and "arm" in names, "invalid recorded streams")
    if reader.source_metadata["collection_source"] != "policy_rollout":
        require_raw("vr" in names, "missing recorded VR stream")
    require_raw(
        set(reader.datasets) == names | ({"depth"} if "camera" in names else set()),
        "recorded streams mismatch",
    )
    require_raw(
        ("hand" in names) == reader.hand_enabled and ("overcurrent" in names) == reader.hand_enabled,
        "hand streams mismatch",
    )
    require_raw(
        set(reader.tactile_channels) <= set(TACTILE_CHANNELS) and (reader.hand_enabled or not reader.tactile_channels),
        "invalid tactile channels",
    )

    for name in sorted(names):
        try:
            data = reader.stream(name)
            if name != "overcurrent":
                validate_samples(reader, name, data, max_age)
        except RawDataError as exc:
            exc.device = "hand" if name == "overcurrent" else name
            raise

def _validate_control_feedback(reader, name, data):
    """求解可使用冻结观测之后的新反馈，但必须在提交前可见。"""
    action_ticks = np.flatnonzero(reader.action_mask)
    control_seq = reader.ticks[f"control_{name}_sequence"][action_ticks]
    reject_first(control_seq == 0, "missing_control_feedback", name, ticks=action_ticks)
    available_ns = data["available_ns"][control_seq - data["sequence"][0]]
    reject_first(
        available_ns > reader.actions["attempt_ns"][action_ticks],
        "feedback_after_submission", name, stamps=available_ns, ticks=action_ticks,
    )

def validate_samples(reader, name, data, max_age):
    """按设备原始时钟验收。插值前史留在 reader 中，验收从首拍引用的样本开始。"""
    ticks = reader.ticks
    cutoff_ns = ticks["cutoff_ns"]
    sensor_seq = ticks[name + "_sequence"]
    stream_offset = int(sensor_seq[0] - data["sequence"][0])
    data = data[stream_offset:]

    obs_rows = sensor_seq - sensor_seq[0]
    stream_ns = data["recv_ts_ns" if name == "vr" else "timestamp_ns"]
    source_ns = stream_ns[obs_rows]
    reject_first(~sample_is_fresh(source_ns, max_age[name], cutoff_ns), name + "_source_stale", name, stamps=source_ns)

    def sample_tick(i):
        return min(int(cutoff_ns.searchsorted(data["available_ns"][i])), len(ticks) - 1)

    def check(mask, reason, *, start=0):
        if mask.any():
            i = start + int(mask.argmax())
            raise RawDataError(reason, tick=sample_tick(i), device=name, timestamp_ns=int(stream_ns[i]))

    if name in ("arm", "hand"):

        def feedback_tick(i):
            seq = data["sequence"][i]
            used = (sensor_seq == seq) | (ticks[f"control_{name}_sequence"] == seq)
            return int(used.argmax()) if used.any() else sample_tick(i)

        _validate_control_feedback(reader, name, data)
        schema.checked_joint_positions(name, data, feedback_tick)
        if name == "arm":
            check(~np.isfinite(data["qvel"]).all(axis=1), "invalid_joint_velocity")
            return

        for channel in reader.tactile_channels:
            key = "tactile_" + channel
            finger_ns = data[key + "_timestamp_ns"]
            check(~np.isfinite(data[key]).reshape(len(data), -1).all(axis=1), key + "_invalid")
            oldest_ns = finger_ns[obs_rows].min(axis=1)
            reject_first(
                ~sample_is_fresh(oldest_ns, max_age["tactile"], cutoff_ns),
                key + "_stale", name, stamps=oldest_ns,
            )
    elif name == "vr":
        _validate_vr(data, reader.hand_enabled, check)
    elif name == "camera":
        with raw_input():
            period_ns = sampling_period_ns(reader.camera_fps, name="camera.fps")
        check(~rgbd_in_sync(data, period_ns), "rgbd_desync")
        frames = data[:int(obs_rows[-1]) + 1]
        for field in ("color_frame_number", "depth_frame_number"):
            check(np.diff(frames[field]) > 1, field + "_gap", start=1)
    elif name == "cloud":
        _validate_cloud(reader, data, stream_offset, check)

def _validate_vr(data, hand_enabled, check):
    for field in ("wrist_pos", "wrist_quat_wxyz", "landmarks"):
        check(~np.isfinite(data[field]).reshape(len(data), -1).all(axis=1), "invalid_" + field)
    check(~data["wrist_quat_wxyz"].any(axis=1), "zero_wrist_quaternion")

    wrist_ns = data["wrist_recv_ts_ns"]
    hand_ns = data["landmarks_recv_ts_ns"] if hand_enabled else wrist_ns
    check(
        (np.minimum(wrist_ns, hand_ns) != data["recv_ts_ns"]) | (np.maximum(wrist_ns, hand_ns) > data["available_ns"]),
        "invalid_vr_clock",
    )

def _validate_cloud(reader, data, first, check):
    camera = reader.stream("camera")["sequence"]
    check((data["sequence_id"] < camera[0]) | (data["sequence_id"] > camera[-1]), "missing_cloud_source")
    clouds = reader.datasets["cloud"].fields("object_pointcloud")
    for start in range(0, len(data), 64):
        with raw_input():
            points = clouds[first + start:first + start + 64]
        valid = np.isfinite(points).all(axis=(1, 2)) & points.any(axis=(1, 2))
        check(~valid, "invalid_cloud", start=start)

def validate_control(reader, collection):
    ticks, actions, commands = reader.ticks, reader.actions, reader.commands
    for event in reader.events:
        with raw_input():
            name = event["name"].decode()
        if collection == "teleop" and name == "clutch":
            device = "vr"
        elif name.startswith(("camera_source_", "tactile_")) and name.endswith(("_stale", "_unavailable")):
            device = "hand" if name.startswith("tactile_") else "camera"
        else:
            continue
        raise RawDataError(name, tick=int(event["tick"]), timestamp_ns=int(event["timestamp_ns"]), device=device)

    reject_first(
        commands["stage"] != b"complete", "incomplete_submission", "control",
        ticks=commands["tick"], stamps=commands["attempt_ns"],
    )
    holds = commands[commands["kind"] == b"hand_hold"]
    reject_first(
        ~hand_confirmed(holds), "hand_hold_unconfirmed", "hand",
        ticks=holds["tick"], stamps=holds["attempt_ns"],
    )

    active = reader.action_mask
    reasons = reader.rejection
    rejected = active & (reasons != "")
    if rejected.any():
        tick = int(rejected.argmax())
        reason = str(reasons[tick])
        device = reason.partition("_")[0]
        raise RawDataError(reason, tick=tick, device=device if device in ("arm", "hand") else "control")

    phase = ticks["phase"]
    source_ok = (phase == b"HOLD") & ~active & (collection == "dagger_intervention")
    for state, owner in CONTROL_SOURCES[collection].items():
        source_ok |= (phase == state) & (~active | (actions["source"] == owner))
    reject_first(~source_ok, "unexpected_control_source", "control")

    # 首次 VR 配对或推理可跨拍。首条动作之后继续按连续控制验收。
    skip = ticks["skip_reason"]
    waiting = (phase == b"HOLD") & np.isin(skip, HOLD_REASONS)
    waiting[-1] |= skip[-1] == b"stopped_before_submit"
    first_action = int(active.argmax()) if active.any() else len(ticks)
    startup = (b"vr_start", b"vr_pending") if collection == "teleop" else (b"prediction_pending", )
    waiting[:first_action] |= np.isin(skip[:first_action], startup)

    missing = ~active & ~waiting
    if missing.any():
        tick = int(missing.argmax())
        reason = skip[tick].decode() or "missing_action"
        raise RawDataError(reason, tick=tick, device="vr" if reason.startswith("vr_") else "control")

    reject_first(np.r_[False, reader.boundaries.gaps], "control_gap", "control")
    changed = phase[1:] != phase[:-1]
    reject_first(np.r_[False, changed & (np.diff(ticks["generation"]) <= 0)], "unmarked_handoff", "control")
    reject_first(
        np.r_[False, active[1:] & active[:-1] & ~changed & reader.boundaries.breaks],
        "unexpected_hold", "control",
    )

def training_mask(reader, max_age, supervision) -> np.ndarray | None:
    """按 Raw 拍号选择监督行。仅无专家介入的合格 DAgger 轮可以正常跳过。"""
    source = reader.source_metadata
    if issue := schema.interruption_reason(source):
        raise RawDataError(issue, tick=source["failure_tick"], device="control")

    collection = source["collection_source"]
    if supervision is None:
        mask = reader.action_mask
    else:
        owner = SUPERVISION_SOURCES[supervision].get(collection)
        require_raw(owner is not None, f"{collection} outside --supervision {supervision}")
        mask = reader.actions["source"] == owner

    # 未选作监督的拍也可能影响后续动作和观测，仍须整轮验收。
    validate_streams(reader, max_age)
    validate_control(reader, collection)
    if mask.any():
        return mask
    require_raw(collection == "dagger_intervention" and supervision == "human", "no_actions")
    return None
