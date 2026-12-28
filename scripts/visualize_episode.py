import os
import time
from collections import Counter
from itertools import islice
from pathlib import Path
import numpy as np
from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import JOINT_NAMES, TACTILE_FINGER_ORDER, RawDataError
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.features import ObservationFeatures, ObservationSpec
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import logger, require, sample_is_fresh

FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))

def print_episode_info(reader):
    source = reader.source_metadata
    print(reader.path, reader.task_label, reader.num_ticks, "ticks @", reader.control_hz, "Hz")
    print(source["collection_source"], source["termination_reason"])
    if reader.replay_issue:
        print("本轮不可回放", reader.replay_issue)
    elif failures := Counter(filter(None, reader.replay_rejection)):
        print("不参与回放的控制拍", dict(failures))
    for index, (start, stop) in enumerate(reader.replay_ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")

def show_episode(reader, runtime, max_frames):
    require("camera" in reader.datasets and reader.hand_enabled, "viewer needs RGB-D and XHand. Try --info")
    require(max_frames is None or max_frames > 0, "max_frames must be positive")
    ticks = reader.ticks[:max_frames]
    states = {name: reader.latest(name, slice(len(ticks))) for name in JOINT_NAMES}

    camera = reader.camera
    fields = ["fingertip_xyz", "hand_pointcloud", "rgb", "depth"]
    table_plane = None
    if camera.T_xarm_base_from_color is None:
        logger.warning("录制缺少相机外参，跳过场景点云")
    elif runtime.pointcloud.remove_table and reader.parameters.get("table_plane_abcd") is None:
        logger.warning("录制缺少桌面标定，跳过去桌面点云")
    else:
        fields.append("point_cloud")
        if runtime.pointcloud.remove_table:
            table_plane = reader.table_plane

    geometry = ObservationFeatures(ObservationSpec(fields, runtime))
    geometry.configure_camera(camera, table_plane)

    # 在导入 Rerun 前设置日志级别，--info 无需可视化依赖。
    os.environ.setdefault("RUST_LOG", "error")
    import rerun as rr

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        _log_channels(rr, reader, ticks, states, runtime.hand.tactile_max_age_s)
        origin_ns = int(ticks["control_ns"][0])
        for step, tick in enumerate(ticks):
            rr.set_time_sequence("step", step)
            rr.set_time_nanos("time", int(tick["cutoff_ns"]) - origin_ns)
            _log_hand(rr, geometry, states["arm"]["qpos"][step], states["hand"]["qpos"][step])

            if "cloud" in reader.datasets:
                cloud = reader.latest("cloud", step)
                fresh = sample_is_fresh(cloud["timestamp_ns"], runtime.execution.hoi_max_age_s, tick["cutoff_ns"])
                show_cloud = fresh and cloud["sequence_id"] >= tick["camera_floor"]
                if show_cloud:
                    rr.set_time_nanos("time", int(cloud["timestamp_ns"]) - origin_ns)
                _log_points(rr, "object_pointcloud", cloud["object_pointcloud"] if show_cloud else None, colors=[255, 170, 0])

        _log_camera_frames(rr, reader, ticks, geometry)
    finally:
        rr.disconnect()

def _log_camera_frames(rr, reader, ticks, geometry):
    annotations = None
    if "cloud" not in reader.datasets and (reader.path / "hoi.h5").is_file():
        try:
            annotations = reader.read_hoi()
        except (RawDataError, OSError) as exc:
            logger.warning("跳过无效的可选物体标注，%s", exc)

    camera = reader.camera
    intrinsics, base_from_color = camera.color, camera.T_xarm_base_from_color
    pinhole = rr.Pinhole(
        image_from_camera=intrinsics.matrix(),
        resolution=[intrinsics.width, intrinsics.height],
        image_plane_distance=1.25,
    )
    rr.log("camera/color", pinhole, static=True)
    if base_from_color is not None:
        axes = rr.Transform3D(translation=base_from_color[:3, 3], mat3x3=base_from_color[:3, :3], axis_length=0.15)
        rr.log("camera/color", axes, static=True)

    # 每帧归到首次可见的控制拍，RGB 和深度各自保留主机首次接收时间。
    origin_ns, scale_m = int(ticks["control_ns"][0]), camera.require_depth().scale_m
    samples = reader.stream("camera")
    first_step = ticks["camera_sequence"].searchsorted(samples["sequence"])
    needed = first_step < len(ticks)
    frames = reader.iter_camera_frames(needed=needed)
    if len(ticks) < reader.num_ticks:
        frames = islice(frames, int(needed.sum()))

    for frame_idx, frame in enumerate(frames):
        if frame is None:
            continue
        image = geometry.image(frame, keep_empty=True)
        rr.set_time_sequence("step", int(first_step[frame_idx]))

        rr.set_time_nanos("time", int(samples["rgb_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log("camera/color/rgb", rr.Image(image["rgb"], color_model="RGB"))
        rr.set_time_nanos("time", int(samples["depth_timestamp_ns"][frame_idx]) - origin_ns)
        rr.log("depth/image", rr.DepthImage(image["depth"], meter=1.0 / scale_m, depth_range=(0, 10000)))

        rr.set_time_nanos("time", frame["timestamp_ns"] - origin_ns)
        if "point_cloud" in image:
            _log_points(rr, "pcd", image["point_cloud"])
        if annotations is not None:
            points = (
                transform_task_points(annotations.template, annotations.poses[frame_idx], base_from_color)
                if annotations.complete[frame_idx] else None
            )
            _log_points(rr, "object_pointcloud", points, colors=[255, 170, 0])

def _log_points(rr, path: str, points: np.ndarray | None, *, colors=None, radii=0.003) -> None:
    if points is None or not len(points):
        rr.log(path, rr.Clear(recursive=False))
        return
    if points.shape[1] == XYZRGB_DIM:
        colors = (points[:, 3:] * 255.0).astype(np.uint8)
    rr.log(path, rr.Points3D(points[:, :3], colors=colors, radii=radii))

def _log_channels(rr, reader, ticks, states, tactile_max_age_s):
    """按设备对照观测和目标。目标曲线分别使用臂发布时间与手部 SDK 回执时间。"""
    origin_ns, steps = int(ticks["control_ns"][0]), np.arange(len(ticks))
    action_steps = np.flatnonzero(reader.rejection[:len(ticks)] == "")

    def chart(path, values, labels, stamps, idx=steps):
        step = rr.TimeSequenceColumn("step", idx)
        relative_ns = stamps.astype(np.int64) - origin_ns
        for index, (label, column) in enumerate(zip(labels, values.T, strict=True)):
            # 同一设备的关节共用一列时间戳，触觉各指可能来自不同帧。
            series_ns = relative_ns if relative_ns.ndim == 1 else relative_ns[:, index]
            indexes = [step, rr.TimeNanosColumn("time", series_ns)]
            entity = f"{path}/{index}"
            rr.log(entity, rr.SeriesLine(name=label), static=True)
            rr.send_columns(entity, indexes=indexes, columns=rr.Scalar.columns(scalar=column))

    actions = reader.actions
    for device, joint_names in JOINT_NAMES.items():
        names = [name.removeprefix("right_hand_") for name in joint_names]
        chart(f"state/{device}_qpos", states[device]["qpos"], names, states[device]["timestamp_ns"])
        if action_steps.size:
            target_ns = actions["arm_published_ns"] if device == "arm" else actions["sdk_reply_ns"]
            targets = actions[f"{device}_target"][action_steps]
            chart(f"action/action_{device}_joint_target", targets, names, target_ns[action_steps], action_steps)

    hand = states["hand"]
    stamps_ns, cutoff_ns = hand["tactile_aggregate_timestamp_ns"].astype(np.int64), ticks["cutoff_ns"][:, None]
    valid = sample_is_fresh(stamps_ns, tactile_max_age_s, cutoff_ns)
    magnitude = np.hypot.reduce(hand["tactile_aggregate"], axis=2, dtype=np.float64)
    magnitude[~valid] = np.nan
    tactile_ns = np.where(valid, stamps_ns, cutoff_ns)
    fingers = [f"{name} (SDK / 255)" for name in TACTILE_FINGER_ORDER.split(",")]
    chart("state/hand_contact_mag", magnitude, fingers, tactile_ns)

def _log_hand(rr, geometry, arm, hand):
    assert geometry.arm_fk is not None
    pose = geometry.arm_fk.forward(arm) if np.isfinite(arm).all() else None
    tips = cloud = None
    if pose is not None and np.isfinite(hand).all():
        values = geometry.hand_geometry(pose[None], hand[None])
        tips, cloud = values["fingertip_xyz"][0], values["hand_pointcloud"][0]
    _log_points(rr, "hand_pointcloud", cloud, colors=[100, 180, 255])
    _log_points(rr, "fingertips", tips, colors=FINGERTIP_COLORS, radii=0.012)
    _log_points(rr, "eef", pose[None, :3, 3] if pose is not None else None, colors=[(255, 255, 255)], radii=0.020)

if __name__ == "__main__":
    parser = ConfigParser("离线查看 Raw 录制与回执")
    parser.add_argument("episode", type=Path)
    parser.add_argument("--info", action="store_true", help="只打印摘要与回放区间")
    parser.add_argument("--max-frames", type=int, help="只预览前 N 个控制拍")
    cfg, opts = parser.options()
    info = opts["info"]
    with RawEpisodeReader(opts["episode"], tactile=() if info else ("aggregate", )) as reader:
        if info:
            print_episode_info(reader)
        else:
            show_episode(reader, cfg, opts["max_frames"])
