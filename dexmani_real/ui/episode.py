"""将 Raw 的控制拍和各传感器来源时间并排显示在 Rerun。"""

from __future__ import annotations

import logging
import time
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from dexmani_real.configs.perception.pointcloud import XYZRGB_DIM
from dexmani_real.datasets.inspect_episode import aligned_observations, tactile_magnitudes
from dexmani_real.datasets.raw.schema import JOINT_COLUMNS, JOINT_NAMES, TACTILE_FINGER_ORDER
from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector, pinhole_rgb
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.point_cloud import PointCloudProcessor
from dexmani_real.observations.spec import ObservationSpec

if TYPE_CHECKING:
    from dexmani_real.configs.real import RealConfig
    from dexmani_real.datasets.raw.reader import RawEpisodeReader

logger = logging.getLogger(__name__)
FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))


def show_episode(
    reader: RawEpisodeReader,
    runtime: RealConfig,
    *,
    point_cloud: bool,
    max_frames: int | None,
    hoi: bool,
    aligned: bool,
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
    reference = images = None
    if aligned:
        joints, reference, images = aligned_observations(
            reader, runtime, ticks, point_cloud=point_cloud, anchors=anchors
        )
        clocks = dict.fromkeys(joints, np.where(reference, reference, ticks["cutoff_ns"]))
    else:
        states = {name: reader.latest(name, slice(n)) for name in JOINT_NAMES}
        joints = {name: rows["qpos"] for name, rows in states.items()}
        clocks = {name: rows["timestamp_ns"] for name, rows in states.items()}
    camera = reader.calibrated_camera if annotations is not None else reader.read_camera()
    transform = camera.T_xarm_base_from_color
    processor = None
    if point_cloud and transform is None:
        logger.warning("No camera extrinsics: camera point cloud disabled")
    elif point_cloud:
        config = runtime.pointcloud
        config.validate()
        processor = PointCloudProcessor(camera, config, reader.table_plane if config.remove_table else None)
    projector = DepthProjector(camera)
    geometry = ObservationFeatures(ObservationSpec(("fingertip_xyz", "hand_pointcloud")), runtime)
    contact = tactile_magnitudes(reader, runtime, ticks, reference)

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        charts = _log_channels(reader, ticks, contact, joints, clocks)
        _log_camera_geometry(camera)
        layout = _episode_blueprint(charts, camera_in_base=transform is not None)
        rr.send_blueprint(layout, make_active=True, make_default=True)
        for step, tick in enumerate(ticks):
            rr.set_time_sequence("step", step)
            stamp = reference[step] if reference is not None and reference[step] else tick["cutoff_ns"]
            rr.set_time_nanos("time", int(stamp) - origin)
            _log_hand(geometry, joints["arm"][step], joints["hand"][step])
            if images is not None:
                rr.log("source/camera_sequence", rr.Scalar(int(images[step])))
                if not images[step]:
                    for path in ("camera/color/rgb", "depth/image", "pcd", "object_pointcloud"):
                        rr.log(path, rr.Clear(recursive=False))
            if anchors is not None and annotations is None:
                sequence = images[step] if images is not None else None
                _log_live_cloud(reader.latest("cloud", step), tick, sequence, runtime.execution.hoi_max_age_s, origin)
        _log_camera_frames(reader, ticks, images, annotations, camera, projector, processor)
    finally:
        rr.disconnect()


def _log_live_cloud(cloud, tick, sequence, max_age_s, origin) -> None:
    """清除断段前或与当前配图不符的跟踪结果，避免旧物体留在新场景里。"""
    valid = (
        cloud["sequence_id"] >= tick["camera_floor"]
        and tick["cutoff_ns"] - cloud["timestamp_ns"] < max_age_s * 1e9
        and (sequence is None or cloud["sequence_id"] == sequence)
    )
    if valid:
        rr.set_time_nanos("time", int(cloud["timestamp_ns"]) - origin)
    _log_points("object_pointcloud", cloud["object_pointcloud"] if valid else None, colors=[255, 170, 0])


def _camera_frames(reader: RawEpisodeReader, ticks: np.ndarray, images: np.ndarray | None):
    """原生帧归到首次看到它的控制拍。对齐模式下同一张图可被多拍引用。"""
    samples = reader.stream("camera")
    first = int(samples["sequence"][0])
    needed = np.zeros(len(samples), dtype=bool)
    if images is None:
        stop = int(ticks["camera_sequence"][-1]) - first + 1
        first_seen = np.searchsorted(ticks["camera_sequence"], samples["sequence"][:stop])
        needed[:stop] = True
    else:
        steps_by_image: dict[int, list[int]] = {}
        for step, seq in enumerate(images):
            if seq:
                steps_by_image.setdefault(int(seq) - first, []).append(step)
        stop = max(steps_by_image, default=-1) + 1
        needed[list(steps_by_image)] = True

    # 短预览只解码到最后一张配图。整段查看仍需核对未显示的尾帧 PTS。
    frames = reader.iter_camera_frames(needed=needed)
    if len(ticks) < reader.num_ticks:
        frames = islice(frames, stop)
    for i, frame in enumerate(frames):
        if frame is not None:
            yield i, frame, [int(first_seen[i])] if images is None else steps_by_image[i]


def _log_camera_frames(reader, ticks, images, annotations, camera, projector, processor) -> None:
    """复用图像时只投影一次。彩色、深度与联合特征各用自己的来源时间。"""
    origin = int(ticks["control_ns"][0])
    scale = camera.require_depth().scale_m
    samples = reader.stream("camera")
    for i, frame, steps in _camera_frames(reader, ticks, images):
        sample = samples[i]
        rgb = pinhole_rgb(frame["rgb"], projector.maps)
        projection = projector.project(frame["depth"])
        depth = projection.color_counts()
        points = processor.process_projected(projection, rgb) if processor else None
        rgb_ns = int(sample["rgb_timestamp_ns"])
        depth_ns = int(sample["depth_timestamp_ns"])
        obj = None
        if annotations is not None and annotations.complete[i]:
            obj = transform_task_points(annotations.template, annotations.poses[i], camera.T_xarm_base_from_color)
        for step in steps:
            rr.set_time_sequence("step", step)
            rr.set_time_nanos("time", rgb_ns - origin)
            rr.log("camera/color/rgb", rr.Image(rgb, color_model="RGB"))
            if depth_ns != rgb_ns:
                rr.set_time_nanos("time", depth_ns - origin)
            rr.log("depth/image", rr.DepthImage(depth, meter=1.0 / scale, depth_range=(0, 10000)))
            if depth_ns != frame["timestamp_ns"]:
                rr.set_time_nanos("time", frame["timestamp_ns"] - origin)
            if processor is not None:
                _log_points("pcd", points)
            if annotations is not None:
                _log_points("object_pointcloud", obj, colors=[255, 170, 0])


def _episode_blueprint(charts, *, camera_in_base: bool):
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


def _log_camera_geometry(camera: CameraSnapshot) -> None:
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


def _log_points(path: str, points: np.ndarray | None, *, colors=None, radii=0.003) -> None:
    """记录调用方提供的有效 XYZ/XYZRGB；None 和空数组清除已有点。"""

    if points is None or not len(points):
        rr.log(path, rr.Clear(recursive=False))
        return

    if points.shape[1] == XYZRGB_DIM:
        # XYZRGB 中的颜色已归一化，此处恢复为显示格式。
        colors = (points[:, 3:] * 255.0).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors, radii=radii))


def _log_channels(reader, ticks, contact, joints, clocks):
    """按设备对照观测和目标。目标曲线分别使用臂发布时间与手部 SDK 回执时间。"""

    origin = int(ticks["control_ns"][0])
    steps = np.arange(len(ticks))
    submitted = np.flatnonzero(reader.replayable[: len(ticks)])

    def chart(path, values, labels, stamps, idx=steps):
        step = rr.TimeSequenceColumn("step", idx)
        timestamps = stamps.astype(np.int64) - origin
        for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
            ns = timestamps if timestamps.ndim == 1 else timestamps[:, index]
            indexes = [step, rr.TimeNanosColumn("time", ns)]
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
    magnitude, tactile_ns = contact
    fingers = [f"{name} (SDK / 255)" for name in TACTILE_FINGER_ORDER.split(",")]
    return rrb.Tabs(*tabs, chart("state/hand_contact_mag", magnitude, fingers, tactile_ns), active_tab=0)


def _log_hand(geometry, arm, hand):
    """指尖和表面点共用一次手部 FK。实测缺失时清空受影响的图层。"""
    assert geometry.arm_fk is not None
    pose = geometry.arm_fk.forward(arm) if np.isfinite(arm).all() else None
    tips = cloud = None
    if pose is not None and np.isfinite(hand).all():
        values = geometry.hand_geometry(pose[None], hand[None])
        tips, cloud = values["fingertip_xyz"][0], values["hand_pointcloud"][0]
    _log_points("hand_pointcloud", cloud, colors=[100, 180, 255])
    _log_points("fingertips", tips, colors=FINGERTIP_COLORS, radii=0.012)
    _log_points("eef", pose[None, :3, 3] if pose is not None else None, colors=[(255, 255, 255)], radii=0.020)
