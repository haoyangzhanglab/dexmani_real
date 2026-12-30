import os
import time
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
import numpy as np
import zarr
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import TACTILE_FINGER_ORDER, RawDataError, joint_samples
from dexmani_real.datasets.training.zarr_store import read_episode_index
from dexmani_real.kinematics.robot_model import JOINT_NAMES
from dexmani_real.observations.alignment import ObservationUnavailable, align_observation
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.object_template import transform_task_points
from dexmani_real.observations.spec import FIXED_OBSERVATION_SHAPES, ObservationSpec
from dexmani_real.robots.xhand.feedback import TACTILE_CHANNELS
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import logger, require, sample_is_fresh

FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))
CONTACT_COLORS = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
DEFAULT_CONTACT_THRESHOLD = 5.0  # 去偏后的 SDK 计数，仅用于显示。
GEOMETRY_BATCH_SIZE = 64
FINGERS = TACTILE_FINGER_ORDER.split(",")

def _print_age(label, age_ns):
    if len(age_ns):
        p50_ms, p95_ms = np.percentile(age_ns, (50, 95)) * 1e-6
        print(f"{label} P50 {p50_ms:.2f} ms，P95 {p95_ms:.2f} ms")

def _print_reuse(label, ids):
    if len(ids) > 1:
        print(f"{label} 相邻复用 {np.mean(ids[1:] == ids[:-1]):.1%}")

def _print_alignment(cutoff, reference, source):
    _print_age("参考时刻延迟", cutoff - reference)
    _print_age("最早来源年龄", cutoff - source)

def _print_rate(label, stamps_ns):
    elapsed_ns = int(stamps_ns[-1]) - int(stamps_ns[0])
    if elapsed_ns > 0:
        hz = (len(stamps_ns) - 1) * 1e9 / elapsed_ns
        print(f"{label} {hz:.2f} Hz")

def _print_camera_info(samples):
    published_ns = samples["available_ns"]
    rgb_ns = samples["rgb_timestamp_ns"].view(np.int64)
    depth_ns = samples["depth_timestamp_ns"].view(np.int64)
    _print_rate("相机帧组发布", published_ns)
    for label, ids, stamps_ns in (
        ("RGB", samples["color_frame_number"], rgb_ns),
        ("深度", samples["depth_frame_number"], depth_ns),
    ):
        steps = np.diff(ids)
        _print_rate(f"{label} 新帧", stamps_ns[np.r_[True, steps > 0]])
        _print_reuse(label, ids)
        print(f"{label} 帧号缺口 {np.maximum(steps - 1, 0).sum()}")
    _print_age("RGB 与深度接收时间差", np.abs(rgb_ns - depth_ns))
    _print_age("帧组收齐至发布", published_ns - np.maximum(rgb_ns, depth_ns))

def _print_stream_info(reader):
    """逐路统计采样质量，单路数据异常只影响该路的报告。"""
    for name in reader.recorded_streams:
        if name == "overcurrent":
            continue
        try:
            samples = reader.stream(name)
        except RawDataError as exc:
            print(f"{name} 采样数据异常，{exc}")
            continue

        if name == "camera":
            _print_camera_info(samples)
            continue
        _print_rate(f"{name} 采样", samples["recv_ts_ns" if name == "vr" else "timestamp_ns"])
        if name == "hand" and reader.calibration:
            _print_tactile_info(samples, reader.calibration)

def _print_policy_timing(reader):
    ticks = reader.ticks
    aligned = ticks["reference_ns"] > 0
    _print_alignment(
        ticks["cutoff_ns"][aligned], ticks["reference_ns"][aligned], ticks["source_ns"][aligned],
    )
    image_sequences = ticks["image_sequence"]
    _print_reuse("策略相机帧组", image_sequences[aligned & (image_sequences > 0)])

    latencies_ns, windows = reader.policy_latencies_ns()
    if windows:
        print(f"策略请求匹配 {len(latencies_ns)}/{windows}")
        _print_age("请求拍截止至首次确认", latencies_ns)

def _print_tactile_info(hand, calibration):
    hand = hand[hand["timestamp_ns"].searchsorted(calibration.valid_from_ns):]
    if not len(hand):
        return

    hand_ns = hand["timestamp_ns"].view(np.int64)
    _print_age("XHand SDK 查询", np.subtract(hand["reply_ns"], hand_ns, dtype=np.int64))
    for channel in TACTILE_CHANNELS:
        key = f"tactile_{channel}"
        print(f"{channel} 清零最大残差 {calibration.residual_max[channel]:.2f} SDK 计数")
        for i, label in enumerate(FINGERS):
            source_ns = hand[f"{key}_timestamp_ns"][:, i]
            fresh = source_ns == hand_ns
            valid = source_ns >= calibration.valid_from_ns
            cached = valid & ~fresh
            # 首次更新前和末次更新后的等待也计入最长间隔。
            gap_ms = np.diff(hand_ns[fresh], prepend=hand_ns[0], append=hand_ns[-1]).max() * 1e-6
            counts = hand[key][fresh, i].reshape(-1, 3)
            # Z 的下限为 0，正常无接触时不计为饱和。
            xy = counts[:, :2]
            saturated = ((xy == -128) | (xy == 127)).any(axis=1) | (counts[:, 2] == 255)
            saturation = f"{saturated.mean():.2%}" if len(counts) else "—"
            print(
                f"  {label} 更新 {fresh.mean():.1%}，复用 {cached.mean():.1%}，"
                f"最长间隔 {gap_ms:.1f} ms，饱和 {saturation}"
            )
            _print_age(f"  {label} 触觉年龄", np.subtract(hand_ns, source_ns, dtype=np.int64)[valid])

def _print_replay_info(reader):
    if issue := reader.replay_issue:
        print("本轮不可回放", issue)
        return

    ranges = reader.replay_ranges
    if not ranges:
        print("没有满足回放条件的动作")
    for index, (start, stop) in enumerate(ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")

def print_episode_info(reader):
    source = reader.source_metadata
    print(reader.path, reader.task_label, reader.num_ticks, "ticks @", reader.control_hz, "Hz")
    print(source["collection_source"], source["termination_reason"])
    if reader.hand_enabled:
        print("XHand", reader.parameters["hand_device_info"])
        recorded = len(reader.stream("overcurrent"))
        if recorded or source["overcurrent_count"]:
            print(f"XHand 过流告警 {source['overcurrent_count']} 次，Raw 窗口内 {recorded} 次")

    _print_replay_info(reader)
    if source["collection_source"] != "teleop":
        _print_policy_timing(reader)
    _print_stream_info(reader)

@contextmanager
def _viewer(name):
    # 仅查看摘要时无需 Rerun，启动查看器前先设置原生日志级别。
    os.environ.setdefault("RUST_LOG", "error")
    import rerun as rr

    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        yield rr
    finally:
        rr.disconnect()

def show_episode(reader, runtime, max_frames, *, contact_threshold=DEFAULT_CONTACT_THRESHOLD):
    ticks = reader.ticks[:max_frames]
    states = {"arm": joint_samples(reader.stream("arm"), ticks["arm_sequence"])}
    fields = ["eef_pose"]
    if reader.hand_enabled:
        states["hand"] = joint_samples(reader.stream("hand"), ticks["hand_sequence"])
        fields.extend(("fingertip_xyz", "hand_pointcloud"))
    if reader.calibration:
        fields.extend(("taxel_xyz", "taxel_tactile_force"))

    camera = reader.camera if "camera" in reader.datasets else None
    table_plane = None
    if camera:
        fields.extend(("rgb", "depth"))
        if camera.T_xarm_base_from_color is None:
            logger.warning("录制缺少相机外参，跳过场景点云")
        elif runtime.pointcloud.remove_table and reader.parameters.get("table_plane_abcd") is None:
            logger.warning("录制缺少桌面标定，跳过去桌面点云")
        else:
            fields.append("point_cloud")
            if runtime.pointcloud.remove_table:
                table_plane = reader.table_plane

    geometry = ObservationFeatures(ObservationSpec(fields, runtime))
    if camera:
        geometry.configure_camera(camera, table_plane)

    with _viewer(reader.path.name) as rr:
        _log_channels(rr, reader, ticks, states)
        _log_geometry(rr, reader, ticks, states, geometry, contact_threshold)
        if camera:
            _log_camera_frames(rr, reader, ticks, geometry)

def _geometry_batches(count, offset=0):
    for start in range(0, count, GEOMETRY_BATCH_SIZE):
        stop = min(start + GEOMETRY_BATCH_SIZE, count)
        yield slice(offset + start, offset + stop), np.arange(start, stop)

def show_zarr(path: Path, *, index: int, max_frames: int | None, threshold: float, info: bool):
    root = zarr.open_group(str(path), mode="r")
    episodes, ends = read_episode_index(root)
    data = root["data"]
    require(0 <= index < len(ends), f"--episode-index 应在 [0, {len(ends)}) 内")
    first = int(ends[index - 1]) if index else 0
    count = int(ends[index]) - first
    if info:
        print(path, len(ends), "episodes", int(ends[-1]), "frames", list(data))
        print(episodes[index]["name"], episodes[index]["episode_id"], count, "frames")
        meta = root["meta"]
        rows = slice(first, first + count)
        if "cutoff_ns" in meta:
            cutoff = meta["cutoff_ns"][rows]
            _print_alignment(cutoff, meta["reference_ns"][rows], meta["source_ns"][rows])
            for key in ("image_sequence", "hand_sample_sequence"):
                if key in meta:
                    _print_reuse(key, meta[key][rows])
            for channel in TACTILE_CHANNELS:
                key = f"tactile_{channel}_timestamp_ns"
                if key in meta:
                    for finger, stamps in zip(FINGERS, meta[key][rows].T, strict=True):
                        _print_age(f"{channel} {finger} 触觉年龄", cutoff - stamps)
        return

    require(
        "taxel_xyz" in data and "taxel_tactile_force" in data,
        "请用 --preset tactile 导出触点坐标和分布力",
    )
    processing = root.attrs["data_processing"]
    require(
        processing["taxel_xyz"]["clock"] == "tactile_dense_per_finger"
        and processing["taxel_tactile_force"]["unit"] == "sdk_count",
        "触点坐标与分布力的时间或单位不匹配",
    )
    print(episodes[index]["name"], episodes[index]["episode_id"])
    xyz, forces = data["taxel_xyz"], data["taxel_tactile_force"]
    shape = (int(ends[-1]), *FIXED_OBSERVATION_SHAPES["taxel_tactile_force"])
    require(xyz.shape == forces.shape == shape, f"expected paired taxel arrays of shape {shape}")

    if max_frames is not None:
        count = min(count, max_frames)
    reference_ns = root["meta/reference_ns"]
    origin_ns = int(reference_ns[first])
    with _viewer(f"{path.name} [{index}]") as rr:
        for batch, steps in _geometry_batches(count, first):
            points, force = xyz[batch], forces[batch]
            valid = np.isfinite(points).all(axis=(1, 2, 3)) & np.isfinite(force).all(axis=(1, 2, 3))
            times_ns = reference_ns[batch] - origin_ns
            _log_heatmap(rr, steps, times_ns, force[..., 2])
            if not valid.all():
                points, force = points[valid], force[valid]
            _log_contacts(rr, steps, times_ns, valid, points, force, threshold)

def _log_camera_frames(rr, reader, ticks, geometry):
    annotations = None
    if "cloud" not in reader.datasets and (reader.path / "hoi.h5").is_file():
        try:
            annotations = reader.read_hoi()
        except (RawDataError, OSError) as exc:
            logger.warning("跳过无效的可选物体标注，%s", exc)

    camera = reader.camera
    intrinsics = camera.color
    base_from_color = camera.T_xarm_base_from_color
    pinhole = rr.Pinhole(
        image_from_camera=intrinsics.matrix(),
        resolution=[intrinsics.width, intrinsics.height],
        image_plane_distance=1.25,
    )
    rr.log("camera/color", pinhole, static=True)
    if base_from_color is not None:
        axes = rr.Transform3D(
            translation=base_from_color[:3, 3],
            mat3x3=base_from_color[:3, :3],
            axis_length=0.15,
        )
        rr.log("camera/color", axes, static=True)

    # 每帧归到首次可见的控制拍，RGB 和深度各自保留主机首次接收时间。
    origin_ns = int(ticks["control_ns"][0])
    scale_m = camera.require_depth().scale_m
    samples = reader.stream("camera")
    first_step = ticks["camera_sequence"].searchsorted(samples["sequence"])
    needed = first_step < len(ticks)
    for frame_idx, frame in reader.iter_camera_frames(needed=needed):
        image = geometry.image(frame, keep_empty=True)
        rr.set_time_sequence("step", int(first_step[frame_idx]))

        rr.set_time_nanos("time", int(samples["rgb_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log("camera/color/rgb", rr.Image(image["rgb"], color_model="RGB"))
        rr.set_time_nanos("time", int(samples["depth_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log(
            "depth/image",
            rr.DepthImage(image["depth"], meter=1.0 / scale_m, depth_range=(0, 10000)),
        )

        rr.set_time_nanos("time", frame["timestamp_ns"] - origin_ns)
        if "point_cloud" in image:
            _log_points(rr, "pcd", image["point_cloud"])
        if annotations is not None:
            points = None
            if annotations.complete[frame_idx]:
                points = transform_task_points(
                    annotations.template, annotations.poses[frame_idx], base_from_color,
                )
            _log_points(rr, "object_pointcloud", points, colors=[255, 170, 0])

def _log_points(rr, path: str, points: np.ndarray | None, *, colors=None) -> None:
    if points is None or not len(points):
        rr.log(path, rr.Clear(recursive=False))
        return
    if points.shape[1] == XYZRGB_DIM:
        colors = (points[:, 3:] * 255.0).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors, radii=0.003))

def _time_columns(rr, steps, times_ns):
    return [rr.TimeSequenceColumn("step", steps), rr.TimeNanosColumn("time", times_ns)]

def _log_channels(rr, reader, ticks, states):
    """按设备对照观测和目标。目标曲线分别使用臂发布时间与手部 SDK 回执时间。"""
    origin_ns = int(ticks["control_ns"][0])
    steps = np.arange(len(ticks))
    action_steps = np.flatnonzero(reader.rejection[:len(ticks)] == b"")

    def chart(path, values, labels, indexes):
        for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
            entity = f"{path}/{index}"
            rr.log(entity, rr.SeriesLine(name=label), static=True)
            rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=column))

    actions = reader.actions
    for device, state in states.items():
        names = [name.removeprefix("right_hand_") for name in JOINT_NAMES[device]]
        times_ns = np.subtract(state["timestamp_ns"], origin_ns, dtype=np.int64)
        chart(f"state/{device}_qpos", state["qpos"], names, _time_columns(rr, steps, times_ns))
        if action_steps.size:
            target_ns = actions["arm_published_ns"] if device == "arm" else actions["sdk_reply_ns"]
            targets = actions[f"{device}_target"][action_steps]
            indexes = _time_columns(rr, action_steps, target_ns[action_steps] - origin_ns)
            chart(f"action/action_{device}_joint_target", targets, names, indexes)

    if "hand" not in states:
        return
    # 停机反馈可能晚于末拍。完整查看时沿用末拍序号，保留真实采样时间。
    samples = reader.stream("hand")
    preview = len(ticks) < reader.num_ticks
    if preview:
        samples = samples[:samples["sequence"].searchsorted(ticks["hand_sequence"][-1], "right")]
    sample_steps = ticks["hand_sequence"].searchsorted(samples["sequence"])
    np.minimum(sample_steps, len(ticks) - 1, out=sample_steps)
    sample_ns = np.subtract(samples["timestamp_ns"], origin_ns, dtype=np.int64)
    chart(
        "state/hand_current_ma", samples["current_ma"], JOINT_NAMES["hand"],
        _time_columns(rr, sample_steps, sample_ns),
    )
    for event in reader.stream("overcurrent"):
        event_ns = int(event["timestamp_ns"])
        step = ticks["cutoff_ns"].searchsorted(event["available_ns"])
        if preview and step >= len(ticks):
            break
        rr.set_time_sequence("step", int(min(step, len(ticks) - 1)))
        rr.set_time_nanos("time", event_ns - origin_ns)
        joints = np.flatnonzero(event["joint_mask"]).tolist()
        rr.log(
            "overcurrent",
            rr.TextLog(f"{event['operation'].decode()} joints={joints or 'unknown'}", level="WARN"),
        )

    if not reader.calibration:
        return
    # 每次手部更新都保留一行。未更新的指尖在曲线上断开，避免把缓存画成新测量。
    start = samples["timestamp_ns"].searchsorted(reader.calibration.valid_from_ns)
    hand = samples[start:]
    if not len(hand):
        return
    steps, times_ns = sample_steps[start:], sample_ns[start:]
    indexes = _time_columns(rr, steps, times_ns)
    hand_ns = hand["timestamp_ns"]
    force = reader.calibration.force("aggregate", hand["tactile_aggregate"])
    force[hand["tactile_aggregate_timestamp_ns"] != hand_ns[:, None]] = np.nan
    labels = [f"{name} (N)" for name in FINGERS]
    for axis, values in zip("xyz", np.moveaxis(force, -1, 0), strict=True):
        chart(f"state/hand_force_{axis}", values, labels, indexes)
    chart("state/hand_contact_mag", np.linalg.norm(force, axis=-1), labels, indexes)

    # 只取 Z 轴，逐批处理 600 个触点，避免展开整轮三轴浮点副本。
    bias_z = reader.calibration.bias_sdk["dense"][..., 2]
    peaks = np.empty((len(hand), len(FINGERS)), dtype=np.float32)
    for batch, _ in _geometry_batches(len(hand)):
        z = hand["tactile_dense"][batch, ..., 2] - bias_z
        z[hand["tactile_dense_timestamp_ns"][batch] != hand_ns[batch, None]] = np.nan
        peaks[batch] = z.max(axis=-1)
        _log_heatmap(rr, steps[batch], times_ns[batch], z)
    chart("state/hand_peak_z", peaks, FINGERS, indexes)

def _heatmap(z):
    # 拇指至小指横向排列。SDK 序号 i 对应列 i // 12、行 i % 12，远端朝上。
    grid = z.reshape(-1, 5, 10, 12).transpose(0, 3, 1, 2)[:, ::-1]
    valid = np.isfinite(grid)
    intensity = np.sqrt(np.clip(np.where(valid, grid, 0), 0, 255) / 255)
    images = np.full((*grid.shape[:3], 11, 3), 32, dtype=np.uint8)
    rgb = images[..., :10, :]
    rgb[..., 0] = np.minimum(2 * intensity, 1) * 255
    rgb[..., 1] = intensity**2 * 255
    rgb[..., 2] = 0
    rgb[~valid] = 102  # 无新读数的触点显示为 40% 灰。
    return images.reshape(len(z), 12, 55, 3)[:, :, :-1]

def _log_heatmap(rr, steps, times_ns, z):
    images = _heatmap(z)
    fmt = rr.components.ImageFormat(
        images.shape[2], images.shape[1], color_model="RGB", channel_datatype="U8",
    )
    rr.send_columns(
        "tactile/z", indexes=_time_columns(rr, steps, times_ns),
        columns=rr.Image.columns(
            buffer=[frame.tobytes() for frame in images], format=[fmt] * len(images),
        ),
    )

def _log_point_batch(rr, path, steps, times_ns, valid, points, *, colors, radius=0.003):
    """时间轴覆盖整批，points 仅含有效拍，形状为 [有效拍数, 点数, 3]。"""
    palette = np.asarray(colors, dtype=np.uint8)
    solid = palette.ndim == 1
    if palette.ndim < 3:
        palette = np.broadcast_to(palette, (np.count_nonzero(valid), *palette.shape))

    # 同一时间戳可能先清空再恢复，按连续区间发送才能保留先后顺序。
    breaks = np.flatnonzero(valid[1:] != valid[:-1]) + 1
    for start, stop in pairwise([0, *breaks, len(valid)]):
        n = stop - start
        indexes = _time_columns(rr, steps[start:stop], times_ns[start:stop])
        if not valid[start]:
            rr.send_columns(
                path, indexes=indexes,
                columns=rr.Clear.columns(is_recursive=np.zeros(n, dtype=bool)),
            )
            continue

        xyz, points = points[:n], points[n:]
        rgb, palette = palette[:n].reshape(-1, 3), palette[n:]
        per_point = rr.Points3D.columns(
            positions=xyz.reshape(-1, 3), colors=None if solid else rgb,
        ).partition(np.full(n, xyz.shape[1]))
        per_frame = rr.Points3D.columns(colors=rgb if solid else None, radii=np.full(n, radius))
        rr.send_columns(path, indexes=indexes, columns=[*per_point, *per_frame])

def _log_contacts(rr, steps, times_ns, valid, xyz, forces, threshold):
    colors = []
    if len(forces):
        xyz = xyz.reshape(len(forces), -1, 3)
        contact = np.linalg.norm(forces, axis=-1).reshape(xyz.shape[:2]) > threshold
        colors = CONTACT_COLORS[contact.astype(np.uint8)]
    _log_point_batch(rr, "taxels", steps, times_ns, valid, xyz, colors=colors, radius=0.0015)

def _log_taxels(rr, reader, ticks, spec, geometry, steps, times_ns, threshold):
    valid = np.zeros(len(ticks), dtype=bool)
    joint_rows, hand_sequences = [], []
    for i, tick in enumerate(ticks):
        try:
            aligned = align_observation(
                tick, spec, reader.read_range, hoi_sequence=None, calibration=reader.calibration,
            )
        except ObservationUnavailable:
            continue
        qpos = aligned.values["taxel_qpos"]
        if not np.isfinite(qpos).all():
            continue
        joint_rows.append(qpos)
        hand_sequences.append(aligned.hand_sample_sequence)
        valid[i] = True

    xyz = geometry.paired_taxel_xyz(np.stack(joint_rows)) if joint_rows else None
    samples = geometry.hand_samples(
        reader.stream("hand"), np.asarray(hand_sequences, dtype=np.int64), reader.calibration,
    )
    forces = samples["taxel_tactile_force"]
    _log_contacts(rr, steps, times_ns, valid, xyz, forces, threshold)

def _log_geometry(rr, reader, ticks, states, geometry, threshold):
    origin_ns = int(ticks["control_ns"][0])
    max_age_s = geometry.spec.runtime.execution.hoi_max_age_s
    if reader.calibration:
        taxels = ObservationSpec(("taxel_xyz", "taxel_tactile_force"), geometry.spec.runtime)

    for batch, steps in _geometry_batches(len(ticks)):
        cutoff_ns = ticks["cutoff_ns"][batch]
        times_ns = cutoff_ns - origin_ns
        arm_qpos = states["arm"]["qpos"][batch]
        arm_valid = np.isfinite(arm_qpos).all(axis=1)
        base_from_eef = geometry.arm_fk.forward_batch(arm_qpos[arm_valid])
        eef = base_from_eef[:, None, :3, 3]
        _log_point_batch(
            rr, "eef", steps, times_ns, arm_valid, eef,
            colors=[255, 255, 255], radius=0.020,
        )

        if "hand" in states:
            hand_qpos = states["hand"]["qpos"][batch]
            hand_valid = arm_valid & np.isfinite(hand_qpos).all(axis=1)
            # FK 只计算臂关节有效的行，手部掩码也要按相同行序筛选。
            values = geometry.hand_geometry(base_from_eef[hand_valid[arm_valid]], hand_qpos[hand_valid])
            _log_point_batch(
                rr, "fingertips", steps, times_ns, hand_valid, values["fingertip_xyz"],
                colors=FINGERTIP_COLORS, radius=0.012,
            )
            _log_point_batch(
                rr, "hand_pointcloud", steps, times_ns, hand_valid, values["hand_pointcloud"],
                colors=[100, 180, 255],
            )

        if reader.calibration:
            _log_taxels(rr, reader, ticks[batch], taxels, geometry, steps, times_ns, threshold)

        if "cloud" in reader.datasets:
            # 同一帧可能过期或跨段，清空用本拍截止时间，可见点云保留来源时间。
            clouds = reader.latest("cloud", batch)
            visible = sample_is_fresh(clouds["timestamp_ns"], max_age_s, cutoff_ns)
            visible &= clouds["sequence_id"] >= ticks["camera_floor"][batch]
            cloud_times_ns = np.where(visible, clouds["timestamp_ns"], cutoff_ns) - origin_ns
            points = clouds["object_pointcloud"][visible]
            _log_point_batch(
                rr, "object_pointcloud", steps, cloud_times_ns, visible, points,
                colors=[255, 170, 0],
            )

if __name__ == "__main__":
    parser = ConfigParser("离线查看 Raw 录制或 Zarr 触点，红色为 0 未接触，蓝色为 1 接触")
    parser.add_argument("episode", type=Path, help="Raw 单轮目录或含配对触点的 Zarr 目录")
    parser.add_argument("--episode-index", type=int, default=0, help="Zarr 中的轮次，从 0 开始")
    parser.add_argument("--info", action="store_true", help="打印摘要，不启动 Rerun")
    parser.add_argument("--max-frames", type=int, help="只预览前 N 个控制拍")
    parser.add_argument(
        "--contact-threshold", type=float, default=DEFAULT_CONTACT_THRESHOLD,
        help="去偏后的逐点三轴范数超过该值判为接触，单位 SDK 计数，默认 %(default)g",
    )
    cfg, opts = parser.options()
    path, index = opts["episode"].expanduser(), opts["episode_index"]
    limit, threshold = opts["max_frames"], opts["contact_threshold"]
    if limit is not None and limit <= 0:
        parser.error("--max-frames must be positive")
    if not 0 <= threshold < np.inf:
        parser.error("--contact-threshold must be finite and nonnegative")
    if (path / ".zgroup").is_file():
        show_zarr(path, index=index, max_frames=limit, threshold=threshold, info=opts["info"])
    else:
        if index:
            parser.error("--episode-index 仅用于 Zarr")
        with RawEpisodeReader(path, tactile=None) as reader:
            if opts["info"]:
                print_episode_info(reader)
            else:
                show_episode(reader, cfg, limit, contact_threshold=threshold)
