"""按 Raw 的观测与提交时间生成 Rerun 记录，按需逐帧投影 RGB-D。"""

import logging
import time
from collections import Counter

import numpy as np

from dexmani_real.configs.real import RealConfig
from dexmani_real.data.raw.reader import RawReader
from dexmani_real.data.raw.schema import JOINT_COLUMNS, JOINT_NAMES, TACTILE_FINGER_ORDER, RawDataError
from dexmani_real.devices.hand.feedback import tactile_validity
from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector, pinhole_rgb
from dexmani_real.perception.alignment import HISTORY_SAMPLES, Unavailable, align, interpolate_joint, visible_samples
from dexmani_real.perception.features import RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor

logger = logging.getLogger(__name__)
FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))


def episode_blueprint(charts, *, camera_in_base: bool):
    import rerun.blueprint as rrb

    spatial = ["/pcd/**", "/eef/**", "/fingertips/**"]
    if camera_in_base:
        spatial.append("/camera/**")
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Tabs(
                    rrb.Spatial3DView(origin="/", contents=spatial, name="xArm-base"),
                    rrb.Spatial3DView(
                        origin="/",
                        contents=["/hand_pointcloud/**", "/object_pointcloud/**", "/fingertips/**", "/eef/**"],
                        name="Hand & Object",
                    ),
                    active_tab=0,
                ),
                rrb.Spatial2DView(origin="camera/color/rgb", name="RGB"),
                name="3D + RGB",
            ),
            rrb.Spatial2DView(origin="depth/image", name="Depth"),
            charts,
            column_shares=[2, 2, 3],
        )
    )


def log_camera_geometry(camera: CameraSnapshot) -> None:
    import rerun as rr

    intrinsics = camera.color
    rr.log(
        "camera/color",
        rr.Pinhole(
            image_from_camera=intrinsics.matrix(),
            resolution=[intrinsics.width, intrinsics.height],
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=1.25,
        ),
        static=True,
    )
    base_from_color = camera.T_xarm_base_from_color
    if base_from_color is not None:
        rr.log(
            "camera/color",
            rr.Transform3D(translation=base_from_color[:3, 3], mat3x3=base_from_color[:3, :3], axis_length=0.15),
            static=True,
        )


def log_points(path: str, points: np.ndarray | None, *, colors=None, radii=0.003) -> None:
    """记录调用方提供的有效 XYZ/XYZRGB；None 和空数组清除已有点。"""
    import rerun as rr

    if points is None or not len(points):
        rr.log(path, rr.Clear(recursive=False))
        return

    if points.shape[1] == 6:
        # XYZRGB 中的颜色已归一化，此处恢复为显示格式。
        colors = (points[:, 3:] * 255.0).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors, radii=radii))


def aligned_observations(reader, runtime, ticks, *, point_cloud, anchors):
    """策略沿用实际输入。示教按导出规则重建，有物体跟踪时绑定其来源帧。"""
    reference = ticks["reference_ns"].copy()
    images = ticks["image_sequence"].copy()
    latest = ticks["camera_sequence"]
    first = reader.stream("camera")["sequence"][0]
    visible = (images >= np.maximum(first, latest - HISTORY_SAMPLES + 1)) & (images <= latest)
    valid_time = (reference > 0) & (reference <= ticks["cutoff_ns"])
    if ((images != 0) & ~(visible & valid_time)).any():
        raise RawDataError("recorded image outside the visible camera history or invalid reference time")
    if not reader.hand_enabled:
        return {}, reference, images

    visual = "object_pointcloud" if anchors is not None else "point_cloud" if point_cloud else "rgb"
    features = RobotFeatures(("joint_state", visual), runtime.hand_num_points)
    streams = {name: reader.stream(name) for name in features.streams}
    joints = {name: np.full((len(ticks), len(names)), np.nan) for name, names in JOINT_NAMES.items()}
    for i, tick in enumerate(ticks):
        if reference[i]:
            visible = visible_samples(tick, streams, joints)
            for name, rows in visible.items():
                try:
                    joints[name][i], _ = interpolate_joint(rows, int(reference[i]), name, runtime)
                except Unavailable:
                    continue  # 策略可能只用了其中一路，不能为另一路外推。
        elif tick["phase"] not in (b"RUNNING", b"RESUMING", b"RETURNING", b"RETURN_PENDING"):
            try:
                anchor = int(anchors[i]) if anchors is not None else None
                row = align(tick, streams, features, runtime, hoi_sequence=anchor)
            except Unavailable:
                continue
            reference[i], images[i] = row.reference_ns, row.image_sequence
            for name, values in joints.items():
                values[i] = row.values[f"{name}_qpos"]
    return joints, reference, images


def tactile_contact(reader, runtime, ticks, reference=None):
    """逐指展示可见触觉，没有参考或超出同一历史窗口时留空。"""
    rows = reader.stream("hand")
    latest = ticks["hand_sequence"] - rows["sequence"][0]
    idx = latest
    if reference is not None:
        idx = np.minimum(latest, rows["timestamp_ns"].searchsorted(reference, side="right") - 1)
    selected = idx.clip(min=0)
    stamps = rows["tactile_aggregate_timestamp_ns"][selected]
    valid = tactile_validity(stamps, now_ns=ticks["cutoff_ns"][:, None], max_age_s=runtime.hand.tactile_max_age_s)
    if reference is not None:
        visible = (idx >= 0) & (latest - idx < HISTORY_SAMPLES)
        valid &= visible[:, None] & (stamps <= reference[:, None])
    contact = rows["tactile_aggregate"][selected]
    contact[~valid] = np.nan
    return contact


def log_channels(reader, n, submitted, origin, contact, joints, clocks):
    """按设备对照观测和目标。目标曲线分别使用臂发布时间与手部 SDK 回执时间。"""
    import rerun as rr
    import rerun.blueprint as rrb

    steps = np.arange(n)
    submitted = np.flatnonzero(submitted)

    def chart(path, values, labels, stamps, idx=steps):
        indexes = [rr.TimeSequenceColumn("step", idx), rr.TimeNanosColumn("time", stamps.astype(np.int64) - origin)]
        for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
            entity = f"{path}/{index}"
            rr.log(entity, rr.SeriesLine(name=label), static=True)
            rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=column))
        return rrb.TimeSeriesView(origin=path, name=path.rsplit("/", 1)[-1])

    tabs = []
    actions = reader.actions
    for device, clock in (
        ("arm", actions["arm_published_ns"][submitted]),
        ("hand", actions["sdk_reply_ns"][submitted].max(axis=1)),
    ):
        state, action = JOINT_COLUMNS[device]
        names = [name.removeprefix("right_hand_") for name in JOINT_NAMES[device]]
        views = [chart(f"state/{state}", joints[device], names, clocks[device])]
        if submitted.size:
            views.append(chart(f"action/{action}", actions[f"{device}_target"][submitted], names, clock, submitted))
        tabs.append(rrb.Vertical(contents=views, name=device.title()))
    magnitude = np.hypot.reduce(contact, axis=2, dtype=np.float64)
    fingers = [f"{name} (SDK / 255)" for name in TACTILE_FINGER_ORDER.split(",")]
    return rrb.Tabs(*tabs, chart("state/hand_contact_mag", magnitude, fingers, clocks["hand"]), active_tab=0)


def log_hand(geometry, arm, hand):
    """指尖和表面点共用一次手部 FK。实测缺失时清空受影响的图层。"""
    pose = geometry.arm_fk.forward(arm) if np.isfinite(arm).all() else None
    tips = cloud = None
    if pose is not None and np.isfinite(hand).all():
        values = geometry.hand_geometry(pose[None], hand[None])
        tips, cloud = values["fingertip_xyz"][0], values["hand_pointcloud"][0]
    log_points("hand_pointcloud", cloud, colors=[100, 180, 255])
    log_points("fingertips", tips, colors=FINGERTIP_COLORS, radii=0.012)
    log_points("eef", pose[None, :3, 3] if pose is not None else None, colors=[(255, 255, 255)], radii=0.020)


def show_episode(
    reader: RawReader, runtime: RealConfig, *, point_cloud: bool, max_frames: int | None, hoi: bool, aligned: bool
) -> None:
    """低维曲线按列发送，图像和点云只保留当前帧。"""
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if not reader.camera_enabled or not reader.hand_enabled:
        raise ValueError("3D viewer requires RGB-D and XHand. Use --info for reduced recordings.")
    # HOI 与整份 Raw 对齐，预览时仅截取已核对的时间表。
    anchors, annotations = reader.tracking if hoi else (None, None)
    ticks = reader.ticks[:max_frames]
    n = len(ticks)
    origin = int(ticks["control_ns"][0])
    if aligned:
        joints, reference, images = aligned_observations(
            reader, runtime, ticks, point_cloud=point_cloud, anchors=anchors
        )
        clocks = dict.fromkeys(joints, np.where(reference, reference, ticks["cutoff_ns"]))
        steps_by_image: dict[int, list[int]] = {}
        for i, seq in enumerate(images):
            if seq:
                steps_by_image.setdefault(int(seq), []).append(i)
        needed = np.isin(reader.stream("camera")["sequence"], images)
    else:
        states = {name: reader.latest(name, slice(n)) for name in JOINT_NAMES}
        joints = {name: rows["qpos"] for name, rows in states.items()}
        clocks = {name: rows["timestamp_ns"] for name, rows in states.items()}
        needed = None
    frames = reader.iter_camera_frames(needed=needed)
    camera = reader.calibrated_camera if annotations is not None else reader.read_camera()
    scale = camera.require_depth().scale_m
    transform = camera.T_xarm_base_from_color
    processor = None
    if point_cloud and transform is None:
        logger.warning("No camera extrinsics: camera point cloud disabled")
    elif point_cloud:
        config = runtime.pointcloud
        config.validate()
        processor = PointCloudProcessor(camera, config, reader.parameters.get("table_plane_abcd"))
    projector = DepthProjector(camera)
    geometry = RobotFeatures(("fingertip_xyz", "hand_pointcloud"), runtime.hand_num_points)
    contact = tactile_contact(reader, runtime, ticks, reference if aligned else None)
    submitted = reader.replayable[:n]

    import rerun as rr

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        charts = log_channels(reader, n, submitted, origin, contact, joints, clocks)
        log_camera_geometry(camera)
        layout = episode_blueprint(charts, camera_in_base=transform is not None)
        rr.send_blueprint(layout, make_active=True, make_default=True)
        for step, tick in enumerate(ticks):
            rr.set_time_sequence("step", step)
            stamp = reference[step] if aligned and reference[step] else tick["cutoff_ns"]
            rr.set_time_nanos("time", int(stamp) - origin)
            log_hand(geometry, joints["arm"][step], joints["hand"][step])
            if aligned:
                rr.log("source/camera_sequence", rr.Scalar(int(images[step])))
                if not images[step]:
                    for path in ("camera/color/rgb", "depth/image", "pcd", "object_pointcloud"):
                        rr.log(path, rr.Clear(recursive=False))
            if anchors is not None and annotations is None:
                cloud = reader.latest("cloud", step)
                valid = (
                    cloud["sequence_id"] >= tick["camera_floor"]
                    and tick["cutoff_ns"] - cloud["timestamp_ns"] < runtime.execution.hoi_max_age_s * 1e9
                )
                if aligned:
                    valid = valid and cloud["sequence_id"] == images[step]
                log_points("object_pointcloud", cloud["object_pointcloud"] if valid else None, colors=[255, 170, 0])
        for i, frame in enumerate(frames):
            if frame is None:
                continue
            seq = frame["sequence_id"]
            if aligned:
                steps = steps_by_image[seq]
            else:
                step = int(np.searchsorted(ticks["camera_sequence"], seq))
                if step >= n:
                    break
                steps = [step]
            rgb = pinhole_rgb(frame["rgb"], projector.maps)
            projection = projector.project(frame["depth"])
            points = processor.process_projected(projection, rgb) if processor else None
            for step in steps:
                rr.set_time_sequence("step", step)
                rr.set_time_nanos("time", frame["timestamp_ns"] - origin)
                rr.log("camera/color/rgb", rr.Image(rgb, color_model="RGB"))
                rr.log(
                    "depth/image", rr.DepthImage(projection.color_counts(), meter=1.0 / scale, depth_range=(0, 10000))
                )
                if processor is not None:
                    log_points("pcd", points)
                if annotations is not None:
                    obj = None
                    if annotations.complete[i]:
                        obj = transform_task_points(annotations.template, annotations.poses[i], reader.camera_extrinsic)
                    log_points("object_pointcloud", obj, colors=[255, 170, 0])
    finally:
        rr.disconnect()


def print_episode_info(reader: RawReader, runtime: RealConfig, *, hoi: bool, point_cloud: bool) -> None:
    """快速查看数据来源、可用段和标注覆盖，不解码视频。"""
    anchors, annotations = reader.tracking if hoi else (None, None)
    timing = reader.ticks
    source = reader.source_metadata()
    print(f"{reader.path}  ·  {reader.task_label}  ·  {source['collection_source']}")
    rgb = ("已保存" if reader.rgb_path.is_file() else "缺失") if reader.camera_enabled else "未启用"
    print(f"{len(timing)} 行，{reader.control_hz:g} Hz，RGB {rgb}")
    print(f"文件结束原因 {reader.termination_reason}，最终结果 {source['final_termination_reason']}")
    if source["termination_details"] or source["error_stages"]:
        print(f"停止详情 {source['termination_details']}，错误阶段 {source['error_stages']}")
    print("原生样本", {name: len(ds) for name, ds in reader.datasets.items()})
    if reader.hand_enabled:
        affected, uncertain = reader.warning_audit
        count = len(reader.warnings) if reader.warnings is not None else "未采集"
        print(
            "过流事件",
            count,
            "相关位置动作",
            int(affected.sum()),
            "未明确归属",
            uncertain if uncertain is not None else "未采集",
        )
        print("末次手部保持", source["hand_hold"])

    def percentiles(label, ns):
        if len(ns):
            p50, p95 = np.percentile(ns, [50, 95]) / 1e6
            print(f"{label} P50 {p50:.2f} ms，P95 {p95:.2f} ms")

    percentiles("控制周期", np.diff(timing["control_ns"]))
    percentiles("控制开始延迟", timing["control_ns"] - timing["planned_ns"])
    print(
        "跳过控制槽",
        int(np.maximum(0, np.diff(timing["slot"]) - 1).sum()),
        "断段",
        int(np.count_nonzero(np.diff(timing["generation"]))),
    )
    latest = []
    for name in ("arm", "hand", "camera"):
        if name in reader.datasets:
            rows = reader.stream(name)
            stamps = rows["timestamp_ns"].astype(np.int64)
            percentiles(f"{name} 采样间隔", np.diff(stamps))
            latest.append(stamps[timing[name + "_sequence"] - rows["sequence"][0]])
            if name in JOINT_NAMES:
                control = timing[f"control_{name}_sequence"]
                used = control > 0
                measured = stamps[control[used] - rows["sequence"][0]]
                percentiles(f"{name} 求解实测比冻结末帧晚", measured - latest[-1][used])
    if len(latest) > 1:
        percentiles("对齐前各路最新样本时间差", np.ptp(latest, axis=0))
    if reader.camera_enabled:
        camera = reader.stream("camera")
        print(
            "采集期间累计丢帧",
            {key: int(camera[key][-1] - camera[key][0]) for key in ("color_drops", "depth_drops", "queue_drops")},
        )
        _, refs, images = aligned_observations(reader, runtime, timing, point_cloud=point_cloud, anchors=anchors)
        selected = images > 0
        indices = images[selected] - camera["sequence"][0]
        rgb_ns = camera["rgb_timestamp_ns"].astype(np.int64)
        depth_ns = camera["depth_timestamp_ns"].astype(np.int64)
        percentiles("原生 RGB 与深度时间差绝对值", np.abs(rgb_ns - depth_ns))
        percentiles("配图 RGB 与参考时间差绝对值", np.abs(rgb_ns[indices] - refs[selected]))
        percentiles("配图深度与参考时间差绝对值", np.abs(depth_ns[indices] - refs[selected]))
    aligned = timing["source_ns"] > 0
    percentiles("最新策略观测最早来源年龄", (timing["cutoff_ns"] - timing["source_ns"])[aligned])
    commands = reader.commands
    matched = reader.arm_feedback_matches()
    tracked = (commands["arm_feedback_ns"] != 0) | (commands["arm_feedback_sequence"] != 0)
    if invalid := np.count_nonzero(tracked & ~matched):
        print("跟踪反馈来源异常，已从偏差统计排除", invalid)
    for field, label in (("arm_error_rad", "候选目标"), ("previous_arm_error_rad", "前一目标")):
        errors = commands[field]
        valid = matched & np.isfinite(errors).all(axis=1)
        if valid.any():
            p95 = np.percentile(np.rad2deg(np.abs(errors[valid])), 95, axis=0)
            print(f"臂{label}与实测各轴绝对偏差 P95 (°)，{valid.sum()} 次", p95.round(3).tolist())
    sent = commands["servo_ok"]
    print("提交记录", dict(Counter(commands["kind"].astype(str).tolist())), "臂首次伺服成功", int(sent.sum()))
    percentiles("臂发布至首次伺服调用", (commands["servo_started_ns"] - commands["arm_published_ns"])[sent])
    confirmed = commands["hand_confirmed_ns"] > 0
    percentiles("手部首次写入至确认", (commands["hand_confirmed_ns"] - commands["sdk_started_ns"][:, 0])[confirmed])
    percentiles("控制开始至手部确认", (reader.actions["hand_confirmed_ns"] - timing["control_ns"])[reader.replayable])
    print("未通过回放检查", dict(Counter(reader.rejection[reader.rejection != ""].tolist())))
    print("控制事件", dict(Counter(reader.events["name"].astype(str).tolist())))
    if reason := source["recording_truncated_reason"]:
        print(f"截断原因 {reason}")
    if source["has_submission_failure_report"]:
        print("存在提交故障记录，请核对 episode.json")
    for index, (start, stop) in enumerate(reader.replay_ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")
    if anchors is not None and annotations is None:
        print(f"HOI  实时点云，引用 {len(np.unique(anchors))} 个相机帧")
    elif annotations is not None:
        names = ", ".join(annotations.template["object_names"])
        print(f"HOI  {names}，完整场景 {annotations.complete.sum()}/{len(annotations.complete)}")
