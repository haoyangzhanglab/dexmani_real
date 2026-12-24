import os
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np

from dexmani_real.configs.real import XYZRGB_DIM
from dexmani_real.datasets.raw.reader import RawEpisodeReader
from dexmani_real.datasets.raw.schema import JOINT_NAMES, TACTILE_FINGER_ORDER, RawDataError, interruption_reason
from dexmani_real.object_tracking.task import transform_task_points
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.spec import ObservationSpec
from dexmani_real.ui.cli import ConfigParser
from dexmani_real.utils import logger, require

FINGERTIP_COLORS = ((255, 60, 60), (60, 255, 60), (60, 120, 255), (255, 200, 40), (220, 60, 255))


def print_episode_info(reader, annotations):
    source = reader.source_metadata()
    print(reader.path, reader.task_label, reader.num_ticks, "ticks @", reader.control_hz, "Hz")
    print(source["collection_source"], interruption_reason(source) or source["final_termination_reason"])
    print("原生样本", {name: len(ds) for name, ds in reader.datasets.items()})
    print("RGB", reader.rgb_path.is_file(), "臂首次伺服成功", reader.commands["servo_ok"].sum())
    print("未通过回放检查", dict(Counter(reader.rejection[~reader.replayable])))
    for index, (start, stop) in enumerate(reader.replay_ranges):
        owner = reader.actions["source"][start].decode()
        print(f"回放候选段 {index}  [{start}, {stop})  {owner}")
    if annotations is not None:
        names = ", ".join(annotations.template["object_names"])
        print(f"HOI  {names}，完整场景 {annotations.complete.sum()}/{len(annotations.complete)}")


def show_episode(reader, runtime, annotations, max_frames):
    require(reader.camera_enabled and reader.hand_enabled, "viewer needs RGB-D and XHand. Try --info")
    require(max_frames is None or max_frames > 0, "max_frames must be positive")
    ticks = reader.ticks[:max_frames]
    states = {name: reader.latest(name, slice(len(ticks))) for name in JOINT_NAMES}
    camera = reader.calibrated_camera if annotations is not None else reader.read_camera()
    fields = ["fingertip_xyz", "hand_pointcloud", "rgb", "depth"]
    plane = None
    if camera.T_xarm_base_from_color is None:
        logger.warning("录制缺少相机外参，跳过场景点云")
    elif runtime.pointcloud.remove_table and reader.parameters.get("table_plane_abcd") is None:
        logger.warning("录制缺少桌面标定，跳过去桌面点云")
    else:
        fields.append("point_cloud")
        if runtime.pointcloud.remove_table:
            plane = reader.table_plane
    geometry = ObservationFeatures(ObservationSpec(fields), runtime)
    geometry.configure_camera(camera, plane)

    os.environ.setdefault("RUST_LOG", "error")
    import rerun as rr

    name = reader.path.name
    rr.init(f"DexMani - {name}", recording_id=f"{name}-{time.time_ns()}")
    try:
        rr.spawn()
        _log_channels(rr, reader, ticks, states, runtime.hand.tactile_max_age_s)
        origin = int(ticks["control_ns"][0])
        for step, tick in enumerate(ticks):
            rr.set_time_sequence("step", step)
            rr.set_time_nanos("time", int(tick["cutoff_ns"]) - origin)
            _log_hand(rr, geometry, states["arm"]["qpos"][step], states["hand"]["qpos"][step])
            if "cloud" in reader.datasets:
                cloud = reader.latest("cloud", step)
                age = tick["cutoff_ns"] - cloud["timestamp_ns"]
                valid = cloud["sequence_id"] >= tick["camera_floor"] and age < runtime.execution.hoi_max_age_s * 1e9
                if valid:
                    rr.set_time_nanos("time", int(cloud["timestamp_ns"]) - origin)
                _log_points(
                    rr, "object_pointcloud", cloud["object_pointcloud"] if valid else None, colors=[255, 170, 0]
                )
        _log_camera_frames(rr, reader, ticks, camera, geometry, annotations)
    finally:
        rr.disconnect()


def _log_camera_frames(rr, reader, ticks, camera, geometry, annotations):
    k, pose = camera.color, camera.T_xarm_base_from_color
    image = rr.Pinhole(image_from_camera=k.matrix(), resolution=[k.width, k.height], image_plane_distance=1.25)
    rr.log("camera/color", image, static=True)
    if pose is not None:
        axes = rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3], axis_length=0.15)
        rr.log("camera/color", axes, static=True)

    origin, scale = int(ticks["control_ns"][0]), camera.require_depth().scale_m
    samples = reader.stream("camera")
    # 每个原生相机帧归入首次可见的控制拍，时间轴沿用各通道的原始时钟。
    steps = ticks["camera_sequence"].searchsorted(samples["sequence"])
    needed = steps < len(ticks)
    frames = reader.iter_camera_frames(needed=needed)
    if len(ticks) < reader.num_ticks:
        frames = islice(frames, int(needed.sum()))
    for i, frame in enumerate(frames):
        if frame is None:
            continue
        image = geometry.image(frame, keep_empty=True)
        rr.set_time_sequence("step", int(steps[i]))
        rr.set_time_nanos("time", int(samples["rgb_timestamp_ns"][i]) - origin)
        rr.log("camera/color/rgb", rr.Image(image["rgb"], color_model="RGB"))
        rr.set_time_nanos("time", int(samples["depth_timestamp_ns"][i]) - origin)
        rr.log("depth/image", rr.DepthImage(image["depth"], meter=1.0 / scale, depth_range=(0, 10000)))
        rr.set_time_nanos("time", frame["timestamp_ns"] - origin)
        if "point_cloud" in image:
            _log_points(rr, "pcd", image["point_cloud"])
        if annotations is not None:
            points = (
                transform_task_points(annotations.template, annotations.poses[i], pose)
                if annotations.complete[i]
                else None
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

    actions = reader.actions
    for device, joint_names in JOINT_NAMES.items():
        names = [name.removeprefix("right_hand_") for name in joint_names]
        chart(f"state/{device}_qpos", states[device]["qpos"], names, states[device]["timestamp_ns"])
        if submitted.size:
            clock = actions["arm_published_ns"] if device == "arm" else actions["sdk_reply_ns"].max(axis=1)
            targets = actions[f"{device}_target"][submitted]
            chart(f"action/action_{device}_joint_target", targets, names, clock[submitted], submitted)
    hand = states["hand"]
    stamps = hand["tactile_aggregate_timestamp_ns"].astype(np.int64)
    cutoff = ticks["cutoff_ns"][:, None]
    valid = (stamps > 0) & (cutoff - stamps < int(tactile_max_age_s * 1e9))
    magnitude = np.hypot.reduce(hand["tactile_aggregate"], axis=2, dtype=np.float64)
    magnitude[~valid] = np.nan
    tactile_ns = np.where(valid, stamps, cutoff)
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
    with parser.options() as (cfg, opts):
        info = opts["info"]
        with RawEpisodeReader(opts["episode"], tactile=() if info else ("aggregate",)) as reader:
            annotations = None
            if "cloud" not in reader.datasets and (reader.path / "hoi.h5").is_file():
                try:
                    annotations = reader.read_hoi()
                except (RawDataError, OSError) as exc:
                    logger.warning("跳过无效的可选物体标注，%s", exc)
            if info:
                print_episode_info(reader, annotations)
            else:
                show_episode(reader, cfg, annotations, opts["max_frames"])
