"""按 Raw 的观测与提交时间生成 Rerun 记录，按需逐帧投影 RGB-D。"""

import logging
import time
from collections.abc import Iterable, Sequence
from typing import cast

import numpy as np

from dexmani_real.config.calibration import load_table_plane
from dexmani_real.config.real import RealConfig
from dexmani_real.data.reader import RawReader
from dexmani_real.data.schema import TACTILE_FINGER_ORDER
from dexmani_real.geometry.camera import CameraIntrinsics, init_undistort_maps, pinhole_depth, pinhole_rgb
from dexmani_real.geometry.robot_model import ARM_DOF
from dexmani_real.perception.features import RobotFeatures
from dexmani_real.perception.pointcloud import PointCloudProcessor

logger = logging.getLogger(__name__)
FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))


def episode_blueprint(series_groups: Iterable[tuple[str, Sequence[str]]], *, camera_in_base: bool = False):
    import rerun.blueprint as rrb

    spatial = ["/pcd/**", "/eef/**", "/fingertips/**"]
    if camera_in_base:
        spatial.append("/camera/**")
    tabs = [
        rrb.Vertical(
            contents=[rrb.TimeSeriesView(origin=path, name=path.rsplit("/", 1)[-1]) for path in paths], name=name
        )
        for name, paths in series_groups
    ]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Tabs(
                    rrb.Spatial3DView(origin="/", contents=spatial, name="xArm-base"),
                    rrb.Spatial3DView(origin="/", contents=["/pcd/**"], name="Point Cloud"),
                    rrb.Spatial3DView(
                        origin="/",
                        contents=["/hand_pointcloud/**", "/object_pointcloud/**", "/fingertips/**", "/eef/**"],
                        name="Hand Point Cloud",
                    ),
                    active_tab=0,
                ),
                rrb.Spatial2DView(origin="camera/color/rgb", name="RGB"),
                name="3D + RGB",
            ),
            rrb.Spatial2DView(origin="depth/image", name="Depth"),
            rrb.Tabs(contents=tabs, active_tab=0, name="Time Series"),
            column_shares=[2, 2, 3],
        )
    )


def log_camera_geometry(intrinsics: CameraIntrinsics, base_from_color: np.ndarray | None = None) -> None:
    import rerun as rr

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


def log_series(path: str, values: np.ndarray, *, labels: Sequence[str], indexes) -> None:
    """批量发送一组曲线；双时间轴由数据来源显式提供。"""
    import rerun as rr

    for index, label in enumerate(labels):
        entity = f"{path}/{index}"
        rr.log(entity, rr.SeriesLine(name=label), static=True)
        rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=values[:, index]))


def log_channels(timing, elapsed_ns, arm, hand, targets, submitted, contact) -> dict[str, list[str]]:
    """状态曲线使用实际观测时间，两种动作曲线各自使用对应设备的提交时间。"""
    import rerun as rr

    steps = np.arange(len(timing))
    submitted = np.flatnonzero(submitted)
    magnitude = np.hypot.reduce(contact, axis=2, dtype=np.float64)
    groups: dict[str, list[str]] = {}
    force_labels = tuple(f"{axis} (SDK / 255)" for axis in ("Fx", "Fy", "Fz"))
    finger_labels = tuple(f"{finger} (SDK / 255)" for finger in TACTILE_FINGER_ORDER.split(","))
    for group, field, values, clock, labels in (
        ("State", "arm_qpos", arm, None, None),
        ("State", "hand_qpos", hand, None, None),
        ("Action", "action_arm_joint_target", targets[:, :ARM_DOF], "action_arm_publish_ns", None),
        ("Action", "action_hand_joint_target", targets[:, ARM_DOF:], "action_hand_sdk_reply_ns", None),
        ("Contact Force", "hand_contact_mag", magnitude, None, finger_labels),
        ("Contact Force", "hand_force_thumb", contact[:, 0], None, force_labels),
        ("Contact Force", "hand_force_index", contact[:, 1], None, force_labels),
    ):
        path = f"{'action' if clock else 'state'}/{field}"
        row_ids, times = steps, elapsed_ns
        if clock:
            if not submitted.size:
                continue
            row_ids, values = submitted, values[submitted]
            times = timing[clock][submitted] - timing["observation_ns"][0]
        groups.setdefault(group, []).append(path)
        log_series(
            path,
            values,
            labels=labels or tuple(map(str, range(values.shape[1]))),
            indexes=[rr.TimeSequenceColumn("step", row_ids), rr.TimeNanosColumn("time", times)],
        )
    return groups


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
    timing = reader.read_timing(stop=max_frames, source_clocks=("camera_ns",))
    n = len(timing)
    elapsed_ns = timing["observation_ns"] - timing["observation_ns"][0]
    objects = None
    if hoi and (reader.path / "hoi.h5").is_file():
        annotations, _ = reader.read_hoi(timing=timing)
        objects = annotations["object_pointcloud"]
        valid = annotations["object_valid"][:n].all(axis=1)
    if not reader.rgb_path.is_file():
        raise FileNotFoundError(reader.rgb_path)
    depth = reader["depth"]
    camera = reader.read_camera()
    maps = init_undistort_maps(camera.color)
    scale = cast(float, camera.depth_scale_m)
    transform = camera.T_xarm_base_from_color
    processor = None
    if point_cloud and transform is None:
        logger.warning("No camera extrinsics: camera point cloud disabled")
    elif point_cloud:
        config = runtime.pointcloud
        config.validate()
        plane = load_table_plane(runtime.environment.table_plane_path) if config.remove_table else None
        processor = PointCloudProcessor(camera, config, plane)
        logger.info(
            "Canonical point cloud enabled: N=%d table=%s",
            config.num_points,
            "enabled" if plane is not None else "disabled",
        )
    logger.info("Frames=%d", n)
    geometry = RobotFeatures(("fingertip_xyz", "hand_pointcloud"), runtime.hand_pointcloud.num_points)
    arm, hand = reader["arm_qpos"][:n], reader["hand_qpos"][:n]
    targets, submitted = reader.read_actions(timing)
    contact = reader["hand_contact"][:n]

    import rerun as rr

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        groups = log_channels(timing, elapsed_ns, arm, hand, targets, submitted, contact)
        log_camera_geometry(camera.color, transform)
        layout = episode_blueprint(groups.items(), camera_in_base=transform is not None)
        rr.send_blueprint(layout, make_active=True, make_default=True)
        for step, rgb in enumerate(reader.iter_rgb_frames(timing, skip_repeats=True)):
            rr.set_time_sequence("step", step)
            rr.set_time_nanos("time", int(elapsed_ns[step]))
            if rgb is not None:
                raw = depth[step]
                rr.log("camera/color/rgb", rr.Image(pinhole_rgb(rgb, maps), color_model="RGB"))
                rr.log(
                    "depth/image", rr.DepthImage(pinhole_depth(raw, maps), meter=1.0 / scale, depth_range=(0, 10000))
                )
                if processor is not None:
                    log_points("pcd", processor.process(raw, rgb))
            log_hand(geometry, arm[step], hand[step])
            if objects is not None:
                points = objects[step] if valid[step] else None
                if points is not None and not np.isfinite(points).all():
                    raise ValueError(f"object_pointcloud contains nonfinite coordinates at row {step}")
                log_points("object_pointcloud", points, colors=[255, 170, 0])
    finally:
        rr.disconnect()
