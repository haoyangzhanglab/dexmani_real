"""按 Raw 的观测与提交时间生成 Rerun 记录，按需逐帧投影 RGB-D。"""

import logging
import time

import numpy as np

from dexmani_real.configs.real import RealConfig
from dexmani_real.devices.hand.feedback import tactile_validity
from dexmani_real.geometry.camera import CameraSnapshot, DepthProjector, pinhole_rgb
from dexmani_real.geometry.robot_model import ARM_DOF
from dexmani_real.perception.features import RobotFeatures
from dexmani_real.perception.hoi import transform_task_points
from dexmani_real.perception.pointcloud import PointCloudProcessor
from dexmani_real.storage.hdf5_reader import RawReader
from dexmani_real.storage.schema import JOINT_COLUMNS, JOINT_NAMES, TACTILE_FINGER_ORDER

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


def log_channels(timing, elapsed_ns, arm, hand, targets, submitted, contact):
    """按设备对照观测和目标。目标曲线分别使用臂发布时间与手部 SDK 回执时间。"""
    import rerun as rr
    import rerun.blueprint as rrb

    steps = np.arange(len(timing))
    submitted = np.flatnonzero(submitted)
    observed = [rr.TimeSequenceColumn("step", steps), rr.TimeNanosColumn("time", elapsed_ns)]

    def chart(path, values, labels, *, clock=None):
        indexes = observed
        if clock is not None:
            times = timing[clock][submitted] - timing["observation_ns"][0]
            indexes = [rr.TimeSequenceColumn("step", submitted), rr.TimeNanosColumn("time", times)]
            values = values[submitted]
        for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
            entity = f"{path}/{index}"
            rr.log(entity, rr.SeriesLine(name=label), static=True)
            rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=column))
        return rrb.TimeSeriesView(origin=path, name=path.rsplit("/", 1)[-1])

    tabs = []
    for device, measured, joint_targets, clock in (
        ("arm", arm, targets[:, :ARM_DOF], "action_arm_publish_ns"),
        ("hand", hand, targets[:, ARM_DOF:], "action_hand_sdk_reply_ns"),
    ):
        state, action = JOINT_COLUMNS[device]
        names = [name.removeprefix("right_hand_") for name in JOINT_NAMES[device]]
        views = [chart(f"state/{state}", measured, names)]
        if submitted.size:
            views.append(chart(f"action/{action}", joint_targets, names, clock=clock))
        tabs.append(rrb.Vertical(contents=views, name=device.title()))
    magnitude = np.hypot.reduce(contact, axis=2, dtype=np.float64)
    fingers = [f"{name} (SDK / 255)" for name in TACTILE_FINGER_ORDER.split(",")]
    return rrb.Tabs(*tabs, chart("state/hand_contact_mag", magnitude, fingers), active_tab=0)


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
    reader: RawReader, runtime: RealConfig, *, point_cloud: bool, max_frames: int | None = None, hoi: bool = True
) -> None:
    """低维曲线按列发送，图像和点云只保留当前帧。"""
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if not reader.camera_enabled or not reader.hand_enabled:
        raise ValueError("3D viewer requires RGB-D and XHand. Use --info for reduced recordings.")
    # HOI 与整份 Raw 对齐，预览时仅截取已核对的时间表。
    show_hoi = hoi and (reader.path / "hoi.h5").is_file()
    timing = reader.read_timing(
        stop=None if show_hoi else max_frames, source_clocks=("camera_ns", "tactile_aggregate_ns")
    )
    annotations = reader.read_hoi(timing) if show_hoi else None
    timing = timing[:max_frames]
    n = len(timing)
    elapsed_ns = timing["observation_ns"] - timing["observation_ns"][0]
    if not reader.rgb_path.is_file():
        raise FileNotFoundError(reader.rgb_path)
    frames = reader.iter_camera_frames(timing)
    camera = reader.calibrated_camera if show_hoi else reader.read_camera()
    scale = camera.require_depth().scale_m
    transform = camera.T_xarm_base_from_color
    processor = None
    if point_cloud and transform is None:
        logger.warning("No camera extrinsics: camera point cloud disabled")
    elif point_cloud:
        config = runtime.pointcloud
        config.validate()
        processor = PointCloudProcessor(camera, config, runtime.load_pointcloud_plane())
    projector = processor.projector if processor is not None else DepthProjector(camera)
    geometry = RobotFeatures(("fingertip_xyz", "hand_pointcloud"), runtime.hand_num_points)
    arm, hand = reader["arm_qpos"][:n], reader["hand_qpos"][:n]
    targets, submitted = reader.read_actions(timing)
    contact = reader["hand_contact"][:n]
    stamps = timing["tactile_aggregate_ns"]
    contact[
        ~tactile_validity(stamps, now_ns=timing["observation_ns"][:, None], max_age_s=runtime.hand.tactile_max_age_s)
    ] = np.nan

    import rerun as rr

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        charts = log_channels(timing, elapsed_ns, arm, hand, targets, submitted, contact)
        log_camera_geometry(camera)
        layout = episode_blueprint(charts, camera_in_base=transform is not None)
        rr.send_blueprint(layout, make_active=True, make_default=True)
        for step, frame in enumerate(frames):
            rr.set_time_sequence("step", step)
            rr.set_time_nanos("time", int(elapsed_ns[step]))
            if frame is not None:
                rgb = pinhole_rgb(frame["rgb"], projector.maps)
                projection = projector.project(frame["depth"])
                rr.log("camera/color/rgb", rr.Image(rgb, color_model="RGB"))
                rr.log(
                    "depth/image", rr.DepthImage(projection.color_counts(), meter=1.0 / scale, depth_range=(0, 10000))
                )
                if processor is not None:
                    log_points("pcd", processor.process_projected(projection, rgb))
            log_hand(geometry, arm[step], hand[step])
            if annotations is not None:
                points = None
                if annotations.complete[step]:
                    points = transform_task_points(
                        annotations.template, annotations.poses[step], reader.camera_extrinsic
                    )
                log_points("object_pointcloud", points, colors=[255, 170, 0])
    finally:
        rr.disconnect()


def print_episode_info(reader: RawReader, *, hoi: bool = True) -> None:
    """快速查看数据来源、可用段和标注覆盖，不解码视频。"""
    show_hoi = hoi and (reader.path / "hoi.h5").is_file()
    clocks = ["arm_ns"]
    if reader.hand_enabled:
        clocks.append("hand_ns")
    if reader.camera_enabled:
        clocks.append("camera_ns")
    timing = reader.read_timing(source_clocks=clocks)
    source = reader.source_metadata()
    print(f"{reader.path}  ·  {reader.task_label}  ·  {source['collection_source']}")
    rgb = ("已保存" if reader.rgb_path.is_file() else "缺失") if reader.camera_enabled else "未启用"
    print(f"{len(timing)} 行，{reader.control_hz:g} Hz，RGB {rgb}")
    print(f"文件结束原因 {reader.termination_reason}，最终结果 {source['final_termination_reason']}")
    if source["termination_details"] or source["error_stages"]:
        print(f"停止详情 {source['termination_details']}，错误阶段 {source['error_stages']}")
    reader.read_action_events(timing)
    if reason := source["recording_truncated_reason"]:
        print(f"截断原因 {reason}")
    if source["has_submission_failure_report"]:
        print("存在提交故障记录，请核对 episode.json")
    submitted = timing["action_arm_publish_ns"] > 0
    for index, (start, stop) in enumerate(reader.segments):
        print(f"段 {index}  [{start}, {stop})，完整提交 {submitted[start:stop].sum()}/{stop - start}")
    if show_hoi:
        annotations = reader.read_hoi(timing)
        names = ", ".join(annotations.template["object_names"])
        print(f"HOI  {names}，完整场景 {annotations.complete.sum()}/{len(timing)}")
